"""
recognizer.py — Known vs Unknown Face Recognition Module (facenet-pytorch backend)

Compares a detected face crop against a database of known reference images
stored in the `known_faces/` directory.

How it works:
  1. On startup, load every image from known_faces/, crop & align the face,
     and compute its 512-D FaceNet embedding.
  2. On each new face detection, compute the embedding of the detected crop.
  3. Compare using cosine distance (0 = identical faces).
  4. If the minimum distance is below tolerance → KNOWN person, return name.
  5. Otherwise → return "Unknown".

Backend:
  Uses facenet-pytorch (InceptionResnetV1 pretrained on VGGFace2).
  Pure PyTorch — no dlib, no CMake, no Visual Studio required.
  Works on Python 3.14 / Anaconda out of the box.

Known Faces Setup:
  Drop reference images into the `known_faces/` directory:
    known_faces/
      devansh.jpg    → recognized as "devansh"
      Alice.jpg      → recognized as "Alice"

  - One clear, front-facing photo per person works best.
  - Filename (without extension) becomes the display name.
  - Supported formats: .jpg, .jpeg, .png, .bmp

Dependency:
    pip install facenet-pytorch
"""

import os
import cv2
import numpy as np

# Graceful import — don't crash if facenet_pytorch isn't installed
try:
    import torch
    from facenet_pytorch import InceptionResnetV1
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
    def __init__(self, known_faces_dir="known_faces", tolerance=0.7):
        """
        Parameters
        ----------
        known_faces_dir : str
            Path to the directory containing reference face images.
        tolerance : float
            Maximum cosine distance to count as a match (0–1).
            FaceNet cosine distances for same-person crops are typically < 0.5.
            Default 0.7 gives good recall on varying webcam lighting/angles.
        """
        self.known_faces_dir = known_faces_dir
        self.tolerance = tolerance
        self.known_embeddings = []   # list of 512-D torch tensors
        self.known_names = []        # parallel list of name strings
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
                      if FACENET_AVAILABLE else None

        if FACENET_AVAILABLE:
            print(f"[Recognizer] Loading FaceNet model on {self.device}...")
            # pretrained='vggface2' gives best general accuracy
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            print("[Recognizer] FaceNet model ready.")
            self._load_known_faces()

    def _crop_to_tensor(self, bgr_img):
        """Convert a BGR OpenCV image to a normalised FaceNet input tensor."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = _TRANSFORM(pil_img).unsqueeze(0).to(self.device)  # (1, 3, 160, 160)
        return tensor

    @torch.no_grad()
    def _get_embedding(self, bgr_img):
        """Return a unit-normalised 512-D embedding for a BGR face crop."""
        tensor = self._crop_to_tensor(bgr_img)
        embedding = self.model(tensor)          # (1, 512)
        embedding = embedding / embedding.norm(dim=1, keepdim=True)  # L2 normalise
        return embedding.squeeze(0).cpu()       # (512,) tensor on CPU

    def _load_known_faces(self):
        """
        Scan known_faces_dir, compute FaceNet embeddings, and store them.
        Called once at startup.
        """
        if not os.path.isdir(self.known_faces_dir):
            print(f"[Recognizer] No '{self.known_faces_dir}/' directory found.")
            return

        supported_ext = {'.jpg', '.jpeg', '.png', '.bmp'}
        loaded = 0

        for filename in os.listdir(self.known_faces_dir):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in supported_ext:
                continue

            name = os.path.splitext(filename)[0]
            filepath = os.path.join(self.known_faces_dir, filename)

            img = cv2.imread(filepath)
            if img is None:
                print(f"[Recognizer] WARNING: Could not read '{filename}'. Skipping.")
                continue

            h, w = img.shape[:2]
            if h < 20 or w < 20:
                print(f"[Recognizer] WARNING: '{filename}' too small. Skipping.")
                continue

            try:
                embedding = self._get_embedding(img)
                self.known_embeddings.append(embedding)
                self.known_names.append(name)
                loaded += 1
                print(f"[Recognizer] Loaded '{filename}' as '{name}'")
            except Exception as e:
                print(f"[Recognizer] WARNING: Could not embed '{filename}': {e}")

        print(f"[Recognizer] Loaded {loaded} known face(s): {self.known_names}")

    def recognize(self, face_crop_bgr):
        """
        Identify a face crop against the known faces database.

        Parameters
        ----------
        face_crop_bgr : numpy.ndarray
            A BGR image (OpenCV format) cropped to the detected face region.

        Returns
        -------
        str
            The matched person's name, or "Unknown".
        """
        if not FACENET_AVAILABLE or self.model is None:
            return "Unknown"

        if len(self.known_embeddings) == 0:
            return "Unknown"

        h, w = face_crop_bgr.shape[:2]
        if h < 20 or w < 20:
            return "Unknown"

        try:
            query_emb = self._get_embedding(face_crop_bgr)  # (512,) tensor
        except Exception:
            return "Unknown"

        # Stack all known embeddings → (N, 512), compute cosine distances
        known_stack = torch.stack(self.known_embeddings)          # (N, 512)
        # Both query and known are already L2-normalised → dot product = cosine sim
        cosine_sims = torch.mv(known_stack, query_emb)            # (N,)
        cosine_dists = 1.0 - cosine_sims                          # lower = closer

        best_idx = int(torch.argmin(cosine_dists).item())
        best_dist = float(cosine_dists[best_idx].item())

        if best_dist <= self.tolerance:
            return self.known_names[best_idx]
        else:
            return "Unknown"

    def is_available(self):
        """Returns True if facenet_pytorch is installed."""
        return FACENET_AVAILABLE

    def num_known(self):
        """Returns number of registered known faces."""
        return len(self.known_names)
