"""
recognizer.py — Known vs Unknown Face Recognition Module (facenet-pytorch backend)

Compares a detected face crop against a database of known reference images
stored in the `known_faces/` directory.

How it works:
  1. On startup, load every image from known_faces/, optionally align with MTCNN,
     and compute its 512-D FaceNet embedding.
  2. On each new face detection, compute the embedding of the detected crop.
  3. Compare using cosine distance (0 = identical faces).
  4. If the minimum distance is below tolerance AND the gap to the 2nd-best
     match exceeds min_gap → KNOWN person, return name.
  5. Otherwise → return "Unknown".

Multi-reference support:
  You can provide multiple reference images per person in two ways:
    A) Subfolder:   known_faces/Alice/front.jpg, side.jpg, dark.jpg
    B) Name suffix: known_faces/Alice_1.jpg, Alice_2.jpg, Alice_3.jpg
  All embeddings for the same person are averaged at recognition time.

Known Faces Setup:
  Option A (recommended — subfolders):
    known_faces/
      devansh/
        front.jpg
        left.jpg
        right.jpg
      sachdeva/
        front.jpg

  Option B (flat files with suffix):
    known_faces/
      devansh_1.jpg
      devansh_2.jpg
      sachdeva_1.jpg

  - At least 3 clear, front-facing photos per person for best accuracy.
  - Supported formats: .jpg, .jpeg, .png, .bmp

MTCNN alignment:
  When use_mtcnn=True (default), reference images are detected+aligned with
  MTCNN before embedding. This is ONLY done at startup for reference images,
  not for live crops (too slow per-frame). Live crops come from the YOLO
  bounding box which is already a good alignment proxy.

Dependency:
    pip install facenet-pytorch Pillow
"""

import os
import re
import cv2
import numpy as np
import threading

# Graceful import — don't crash if facenet_pytorch isn't installed
try:
    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN
    from PIL import Image
    import torchvision.transforms as transforms

    FACENET_AVAILABLE = True
except ImportError:
    FACENET_AVAILABLE = False
    print("[Recognizer] WARNING: 'facenet-pytorch' not installed.")
    print("[Recognizer]   All faces will be labeled as 'Unknown'.")
    print("[Recognizer]   To enable recognition, run: pip install facenet-pytorch")


# ── Image preprocessing pipeline ─────────────────────────────────────────────
# FaceNet expects 160×160 RGB images, normalized to [-1, 1]
_TRANSFORM = None
if FACENET_AVAILABLE:
    _TRANSFORM = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])


class FaceRecognizer:
    def __init__(self, known_faces_dir="known_faces", tolerance=0.65,
                 min_gap=0.08, use_mtcnn=True, debug=True):
        """
        Parameters
        ----------
        known_faces_dir : str
            Path to the directory containing reference face images or subfolders.
        tolerance : float
            Maximum cosine distance to count as a match (0–1).
            Raised slightly from 0.6 → 0.65 to improve recall on webcam crops.
        min_gap : float
            Minimum difference between best and 2nd-best cosine distance.
            Prevents ambiguous matches when two known faces are close in
            embedding space. Set to 0.0 to disable this check.
        use_mtcnn : bool
            If True, use MTCNN to detect+align faces in reference images before
            embedding. Only applied at startup, not on live crops.
            Greatly improves embedding consistency for reference images.
        debug : bool
            If True, print cosine distances for every recognition attempt.
            Very useful for tuning `tolerance`.
        """
        self.known_faces_dir = known_faces_dir
        self.tolerance = tolerance
        self.min_gap = min_gap
        self.use_mtcnn = use_mtcnn
        self.debug = debug

        # Embeddings: {name: [embedding1, embedding2, ...]}
        # Multiple embeddings per person are averaged at recognition time.
        self.known_embeddings_by_name = {}  # {name: list of (512,) tensors}

        # Flat parallel lists used during recognition (rebuilt after each load)
        self.known_embeddings = []   # list of 512-D torch tensors (averaged per person)
        self.known_names = []        # parallel list of name strings

        self.model = None
        self.mtcnn = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
                      if FACENET_AVAILABLE else None
        self._lock = threading.Lock()   # Protect embeddings during hot-reload

        if FACENET_AVAILABLE:
            print(f"[Recognizer] Loading FaceNet model on {self.device}...")
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            print("[Recognizer] FaceNet model ready.")

            if use_mtcnn:
                # MTCNN for reference-image alignment only (keeps_all=False: best face)
                self.mtcnn = MTCNN(
                    image_size=160, margin=20, keep_all=False,
                    device=self.device, post_process=True
                )
                print("[Recognizer] MTCNN aligner ready (reference images only).")

            self._load_known_faces()

    def _crop_to_tensor(self, bgr_img):
        """Convert a BGR OpenCV image to a normalised FaceNet input tensor."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = _TRANSFORM(pil_img).unsqueeze(0).to(self.device)   # (1, 3, 160, 160)
        return tensor

    @torch.no_grad()
    def _get_embedding(self, bgr_img, use_mtcnn_align=False):
        """
        Return a unit-normalised 512-D embedding for a BGR face crop.

        Parameters
        ----------
        bgr_img : np.ndarray
            BGR face image.
        use_mtcnn_align : bool
            If True, run MTCNN detection + alignment first (for reference images).
            If False, just resize the crop directly (fast path for live video).
        """
        if use_mtcnn_align and self.mtcnn is not None:
            rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            # MTCNN returns a (3, 160, 160) tensor or None if no face found
            aligned = self.mtcnn(pil_img)
            if aligned is None:
                # No face detected by MTCNN — fall back to simple resize
                tensor = self._crop_to_tensor(bgr_img)
            else:
                tensor = aligned.unsqueeze(0).to(self.device)  # (1, 3, 160, 160)
        else:
            tensor = self._crop_to_tensor(bgr_img)

        embedding = self.model(tensor)                          # (1, 512)
        embedding = embedding / embedding.norm(dim=1, keepdim=True)  # L2 normalise
        return embedding.squeeze(0).cpu()                       # (512,) tensor

    def _rebuild_flat_lists(self):
        """
        Rebuild self.known_embeddings and self.known_names from
        self.known_embeddings_by_name by averaging all embeddings per person.
        Called after loading or registering faces.
        Must be called inside self._lock.
        """
        self.known_embeddings = []
        self.known_names = []
        for name, emb_list in self.known_embeddings_by_name.items():
            if not emb_list:
                continue
            stacked = torch.stack(emb_list)   # (N, 512)
            avg_emb = stacked.mean(dim=0)
            avg_emb = avg_emb / avg_emb.norm()  # Re-normalise after averaging
            self.known_embeddings.append(avg_emb)
            self.known_names.append(name)

    def _load_known_faces(self):
        """
        Scan known_faces_dir for reference images, compute FaceNet embeddings,
        and store them.

        Supports:
          - Subfolders: known_faces/PersonName/img1.jpg  → name = 'PersonName'
          - Flat files: known_faces/PersonName_1.jpg     → name = 'PersonName'
          - Legacy:     known_faces/PersonName.jpg       → name = 'PersonName'
        """
        if not os.path.isdir(self.known_faces_dir):
            print(f"[Recognizer] No '{self.known_faces_dir}/' directory found.")
            return

        supported_ext = {'.jpg', '.jpeg', '.png', '.bmp'}
        loaded = 0
        embeddings_by_name = {}

        for entry in os.scandir(self.known_faces_dir):
            # ── Subfolder mode: known_faces/Alice/img1.jpg ──────────────
            if entry.is_dir():
                if entry.name.startswith('_'):
                    continue
                person_name = entry.name
                for sub_entry in os.scandir(entry.path):
                    ext = os.path.splitext(sub_entry.name)[1].lower()
                    if ext not in supported_ext:
                        continue
                    emb = self._embed_file(sub_entry.path, sub_entry.name)
                    if emb is not None:
                        embeddings_by_name.setdefault(person_name, []).append(emb)
                        loaded += 1
            # ── Flat file mode: known_faces/Alice.jpg or Alice_2.jpg ────
            elif entry.is_file():
                ext = os.path.splitext(entry.name)[1].lower()
                if ext not in supported_ext:
                    continue
                # Strip suffix: Alice_2.jpg → Alice,  Alice.jpg → Alice
                stem = os.path.splitext(entry.name)[0]
                # If name ends with _N (where N is a digit), strip it
                person_name = re.sub(r'_\d+$', '', stem)
                emb = self._embed_file(entry.path, entry.name)
                if emb is not None:
                    embeddings_by_name.setdefault(person_name, []).append(emb)
                    loaded += 1

        with self._lock:
            self.known_embeddings_by_name = embeddings_by_name
            self._rebuild_flat_lists()

        print(f"[Recognizer] Loaded {loaded} reference image(s) for "
              f"{len(self.known_names)} person(s): {self.known_names}")

    def _embed_file(self, filepath, filename):
        """Load an image file, run MTCNN alignment, compute embedding. Returns tensor or None."""
        img = cv2.imread(filepath)
        if img is None:
            print(f"[Recognizer] WARNING: Could not read '{filename}'. Skipping.")
            return None

        h, w = img.shape[:2]
        if h < 20 or w < 20:
            print(f"[Recognizer] WARNING: '{filename}' too small ({w}x{h}). Skipping.")
            return None

        try:
            emb = self._get_embedding(img, use_mtcnn_align=self.use_mtcnn)
            print(f"[Recognizer] Loaded '{filename}'")
            return emb
        except Exception as e:
            print(f"[Recognizer] WARNING: Could not embed '{filename}': {e}")
            return None

    def register_new_face(self, name: str, bgr_image: np.ndarray) -> bool:
        """
        Register a new person live without restarting.

        Steps:
          1. Validate inputs (name non-empty, image valid, min 20x20).
          2. Sanitize name: strip whitespace, replace spaces with underscores,
             remove characters not in [a-zA-Z0-9_-].
          3. Save bgr_image to self.known_faces_dir/{sanitized_name}.jpg.
          4. Compute FaceNet embedding for bgr_image.
          5. Acquire self._lock.
             - Append embedding to that person's list (supports multi-reference).
             - Rebuild flat lists (re-averages embeddings).
          6. Release self._lock.
          7. Return True on success, False on any failure.

        Parameters
        ----------
        name : str
            Display name entered by user (will be sanitized before saving).
        bgr_image : np.ndarray
            OpenCV BGR numpy array of the face crop (must be CLEAN — no overlays).

        Returns
        -------
        bool
            True if registration succeeded, False otherwise.
        """
        if not FACENET_AVAILABLE or self.model is None:
            print("[Recognizer] register_new_face: FaceNet not available.")
            return False

        try:
            # 1. Validate
            if not name or not name.strip():
                print("[Recognizer] register_new_face: name is empty.")
                return False
            if bgr_image is None or bgr_image.size == 0:
                print("[Recognizer] register_new_face: image is empty.")
                return False
            h, w = bgr_image.shape[:2]
            if h < 20 or w < 20:
                print(f"[Recognizer] register_new_face: image too small ({w}x{h}).")
                return False

            # 2. Sanitize name
            sanitized = name.strip().replace(' ', '_')
            sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '', sanitized)
            if not sanitized:
                print("[Recognizer] register_new_face: sanitized name is empty.")
                return False

            # 3. Save image — use subfolder structure for cleanliness
            person_dir = os.path.join(self.known_faces_dir, sanitized)
            os.makedirs(person_dir, exist_ok=True)
            # Count existing images to avoid overwriting
            existing = [f for f in os.listdir(person_dir)
                        if os.path.splitext(f)[1].lower() in {'.jpg', '.png'}]
            idx = len(existing) + 1
            save_path = os.path.join(person_dir, f"{idx:02d}.jpg")
            cv2.imwrite(save_path, bgr_image)

            # 4. Compute embedding (no MTCNN for live crops — too slow)
            embedding = self._get_embedding(bgr_image, use_mtcnn_align=False)

            # 5 & 6. Update under lock, rebuild flat lists
            with self._lock:
                self.known_embeddings_by_name.setdefault(sanitized, []).append(embedding)
                self._rebuild_flat_lists()
                total = len(self.known_names)

            print(f"[Recognizer] Registered new face: '{sanitized}' "
                  f"({len(self.known_embeddings_by_name[sanitized])} ref(s)) "
                  f"— total known: {total}")
            return True

        except Exception as e:
            print(f"[Recognizer] register_new_face ERROR: {e}")
            return False

    def recognize(self, face_crop_bgr):
        """
        Identify a face crop against the known faces database.

        Uses cosine distance with two-stage filtering:
          1. Best distance must be <= tolerance
          2. Gap between best and 2nd-best must be >= min_gap (prevents
             ambiguous matches between two similar known faces)

        Parameters
        ----------
        face_crop_bgr : numpy.ndarray
            A BGR image (OpenCV format) cropped to the detected face region.
            Should be a CLEAN crop with no drawing overlays.

        Returns
        -------
        str
            The matched person's name, or "Unknown".
        """
        if not FACENET_AVAILABLE or self.model is None:
            return "Unknown"

        h, w = face_crop_bgr.shape[:2]
        if h < 20 or w < 20:
            return "Unknown"

        try:
            query_emb = self._get_embedding(face_crop_bgr, use_mtcnn_align=False)
        except Exception as e:
            if self.debug:
                print(f"[Recognizer] embedding error: {e}")
            return "Unknown"

        with self._lock:
            if len(self.known_embeddings) == 0:
                return "Unknown"

            known_stack = torch.stack(self.known_embeddings)      # (N, 512)
            cosine_sims = torch.mv(known_stack, query_emb)        # (N,)
            cosine_dists = 1.0 - cosine_sims                      # lower = closer

            # Sort by distance for gap check
            sorted_indices = torch.argsort(cosine_dists)
            best_idx = int(sorted_indices[0].item())
            best_dist = float(cosine_dists[best_idx].item())
            best_name = self.known_names[best_idx]

            # Gap check (only meaningful when >1 known person)
            gap_ok = True
            if len(self.known_names) > 1:
                second_idx = int(sorted_indices[1].item())
                second_dist = float(cosine_dists[second_idx].item())
                gap = second_dist - best_dist
                gap_ok = gap >= self.min_gap
                if self.debug:
                    print(f"[Recognizer] Best='{best_name}' dist={best_dist:.4f}  "
                          f"2nd='{self.known_names[second_idx]}' dist={second_dist:.4f}  "
                          f"gap={gap:.4f} ({'OK' if gap_ok else 'AMBIGUOUS'})")
            else:
                if self.debug:
                    print(f"[Recognizer] Best='{best_name}' dist={best_dist:.4f}")

        if best_dist <= self.tolerance and gap_ok:
            return best_name
        else:
            return "Unknown"

    def get_embedding_for_id(self, name):
        """
        Return the averaged embedding for a known person by name.
        Used by main.py for re-ID matching of returning faces.
        Returns None if name not found.
        """
        with self._lock:
            if name not in self.known_embeddings_by_name:
                return None
            emb_list = self.known_embeddings_by_name[name]
            if not emb_list:
                return None
            stacked = torch.stack(emb_list)
            avg = stacked.mean(dim=0)
            return (avg / avg.norm()).cpu()

    def is_available(self):
        """Returns True if facenet_pytorch is installed."""
        return FACENET_AVAILABLE

    def num_known(self):
        """Returns number of registered known persons (not images)."""
        with self._lock:
            return len(self.known_names)
