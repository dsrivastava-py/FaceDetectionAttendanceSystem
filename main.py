"""
main.py — Orchestrator for Face Detection & Attendance Counter

Pipeline per frame:
  1. cap.read()             → grab one BGR NumPy array from webcam/video
  2. [every SKIP_FRAMES]    → detector.detect() runs YOLOv8 inference
     [skipped frames]       → reuse last_boxes so tracker doesn't penalise
  3. tracker.update()       → match boxes to persistent IDs via centroids
  4. Extract face crops     → BEFORE any drawing, so crops are always clean
  5. For each new ID        → recognizer.recognize() → "Name" or "Unknown"
                           → [background thread] save face crop + append CSV row
  6. Re-ID check            → if new centroid matches a deregistered embedding,
                              reuse old label instead of re-recognizing
  7. Draw overlays          → bounding boxes (green=known, red=unknown), ID+name,
                              FPS, face counts, recognition stats, timestamp
  8. out.write(frame)       → write annotated frame to output video
  9. cv2.imshow()           → display in window
 10. Keypress check         → q=quit, r=register unknown, c=capture clean reference

Bug fixes applied (see implementation_plan.md for full analysis):
  - Frame-skip: now passes last_boxes (not []) on skipped frames; tracker is
    notified via is_detection_frame=False so disappeared counters don't tick.
  - Crop extraction: moved BEFORE any drawing overlay to prevent burning text
    into embeddings and reference images.
  - Box mapping: replaced greedy nearest-centroid with 1:1 Hungarian assignment
    (scipy.optimize.linear_sum_assignment) to prevent two IDs stealing same box.
  - id_to_box persistence: reused across skipped frames for consistent drawing.
  - Re-ID cache: when a new centroid appears, compare its embedding to recently
    deregistered IDs to reuse the old label without re-recognition.
  - SKIP_FRAMES set to 1 (every frame detected) for maximum accuracy.
"""

import cv2
import numpy as np
import os
import csv
import time
import queue
import threading
import platform
from datetime import datetime
from scipy.optimize import linear_sum_assignment
from detector import FaceDetector
from tracker import CentroidTracker
from recognizer import FaceRecognizer

# Tkinter + Pillow for the live registration dialog
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

IS_MACOS = platform.system() == 'Darwin'

# ── Configuration constants ────────────────────────────────────────────────────
# Set to 2 to optimize CPU usage while maintaining tracking continuity.
# Frame-skip awareness in centroid tracker handles skipped frames correctly.
SKIP_FRAMES = 2

# Re-ID: max cosine distance to consider a new face "same as" a deregistered ID
REID_TOLERANCE = 0.65

# How many frames to keep re-ID embeddings after deregistration (e.g. 1800 frames = ~1 minute at 30 FPS)
REID_CACHE_FRAMES = 1800


# ── Background I/O Worker ──────────────────────────────────────────────────────
def io_worker(task_queue, csv_path):
    """
    Background daemon thread that handles all disk I/O.

    Pulls tasks off the queue. Each task is a dict:
      { 'person_id': int, 'name': str,
        'timestamp': str, 'img_path': str, 'face_crop': ndarray }

    Runs as a daemon (auto-exits when main thread exits).
    """
    while True:
        try:
            task = task_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if task is None:   # Sentinel value → shutdown signal
            break

        try:
            # Save face crop image (CLEAN — no overlays, captured before drawing)
            if task['face_crop'] is not None and task['face_crop'].size > 0:
                cv2.imwrite(task['img_path'], task['face_crop'])

            # Append row to attendance CSV
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    task['person_id'],
                    task['name'],
                    task['timestamp'],
                    task['img_path']
                ])
        except Exception as e:
            print(f"[IO Worker] Error processing task: {e}")
        finally:
            task_queue.task_done()


# ── Registration Dialog ────────────────────────────────────────────────────────
def show_registration_dialog(face_crop_bgr, object_id, result_queue):
    """
    Launch a blocking tkinter dialog for face registration.
    Designed to run in its own daemon thread — NEVER blocks the OpenCV loop.

    On Register: puts {'action': 'register', 'name': ..., 'object_id': ...,
                        'face_crop': ...} into result_queue and destroys window.
    On Cancel / window-close: puts {'action': 'cancel', 'object_id': ...}.
    """
    root = tk.Tk()
    root.title(f"Register Face — ID {object_id}")
    root.attributes('-topmost', True)
    root.minsize(300, 380)
    root.configure(bg='#1e1e2e')
    root.resizable(False, False)

    # ── Convert BGR → RGB PIL image → resize → PhotoImage ──────────────
    rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).resize((200, 200), Image.LANCZOS)
    photo = ImageTk.PhotoImage(pil_img)

    # ── Styles ──────────────────────────────────────────────────────────
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TEntry', fieldbackground='#2a2a3e', foreground='white',
                    insertcolor='white', borderwidth=0)

    # ── Title label ─────────────────────────────────────────────────────
    tk.Label(
        root, text=f"Register New Face — ID {object_id}",
        bg='#1e1e2e', fg='#cba6f7',
        font=('Segoe UI', 11, 'bold')
    ).pack(pady=(16, 6))

    # ── Face preview ────────────────────────────────────────────────────
    img_label = tk.Label(root, image=photo, bg='#1e1e2e',
                         relief='flat', bd=0)
    img_label.image = photo   # keep reference alive
    img_label.pack(pady=6)

    # ── Name entry ──────────────────────────────────────────────────────
    tk.Label(
        root, text="Name:",
        bg='#1e1e2e', fg='#a6adc8',
        font=('Segoe UI', 10)
    ).pack(anchor='w', padx=30)

    name_var = tk.StringVar()
    entry_frame = tk.Frame(root, bg='#2a2a3e', bd=0)
    entry_frame.pack(fill='x', padx=30, pady=(2, 4))
    entry = tk.Entry(
        entry_frame, textvariable=name_var,
        font=('Segoe UI', 11),
        bg='#2a2a3e', fg='white', insertbackground='white',
        relief='flat', bd=6
    )
    entry.pack(fill='x')
    entry.focus_set()

    # Inline error label (shown when name is blank)
    error_label = tk.Label(
        root, text="", bg='#1e1e2e', fg='#f38ba8',
        font=('Segoe UI', 9)
    )
    error_label.pack()

    # ── Button helpers ───────────────────────────────────────────────────
    def register_action():
        entered = name_var.get().strip()
        if not entered:
            error_label.config(text="⚠ Name cannot be empty")
            entry.focus_set()
            return
        result_queue.put({
            'action': 'register',
            'name': entered,
            'object_id': object_id,
            'face_crop': face_crop_bgr
        })
        root.destroy()

    def cancel_action():
        result_queue.put({'action': 'cancel', 'object_id': object_id})
        root.destroy()

    # Bind Enter key
    entry.bind('<Return>', lambda _: register_action())
    root.protocol('WM_DELETE_WINDOW', cancel_action)

    # ── Buttons ──────────────────────────────────────────────────────────
    btn_frame = tk.Frame(root, bg='#1e1e2e')
    btn_frame.pack(pady=(6, 18))

    cancel_btn = tk.Button(
        btn_frame, text="Cancel",
        command=cancel_action,
        bg='#45475a', fg='white', activebackground='#585b70',
        font=('Segoe UI', 10), relief='flat', padx=16, pady=6, cursor='hand2'
    )
    cancel_btn.pack(side='left', padx=8)

    register_btn = tk.Button(
        btn_frame, text="Register ✓",
        command=register_action,
        bg='#a6e3a1', fg='#1e1e2e', activebackground='#94e2d5',
        font=('Segoe UI', 10, 'bold'), relief='flat', padx=16, pady=6, cursor='hand2'
    )
    register_btn.pack(side='left', padx=8)

    root.mainloop()


def launch_registration_dialog(face_crop_bgr, object_id, result_queue):
    """
    Spawn show_registration_dialog in a daemon thread (non-blocking).
    Makes a defensive copy of the face crop to prevent race conditions.
    """
    crop_copy = face_crop_bgr.copy()
    t = threading.Thread(
        target=show_registration_dialog,
        args=(crop_copy, object_id, result_queue),
        daemon=True,
        name=f"RegistrationDialog-{object_id}"
    )
    t.start()


# ── Hungarian Box Assignment ───────────────────────────────────────────────────
def build_id_to_box_hungarian(objects, boxes):
    """
    Build a 1:1 mapping from tracked object ID to bounding box using the
    Hungarian algorithm (scipy.optimize.linear_sum_assignment).

    Unlike the old greedy nearest-centroid approach, this guarantees that
    each box is assigned to AT MOST ONE object ID — preventing two people
    from sharing the same face crop and getting each other's names.

    Parameters
    ----------
    objects : OrderedDict {objectID: (cx, cy)}
    boxes   : list of (x1, y1, x2, y2)

    Returns
    -------
    dict {objectID: (x1, y1, x2, y2)}
    """
    if not boxes or not objects:
        return {}

    object_ids = list(objects.keys())
    object_centroids = np.array(list(objects.values()), dtype=float)

    box_arr = np.array(boxes, dtype=float)
    box_cx = (box_arr[:, 0] + box_arr[:, 2]) / 2.0
    box_cy = (box_arr[:, 1] + box_arr[:, 3]) / 2.0
    box_centroids = np.column_stack([box_cx, box_cy])

    # Cost matrix: rows=objects, cols=boxes
    dx = object_centroids[:, 0:1] - box_centroids[:, 0]   # (M, N)
    dy = object_centroids[:, 1:2] - box_centroids[:, 1]   # (M, N)
    cost = np.sqrt(dx**2 + dy**2)

    row_ind, col_ind = linear_sum_assignment(cost)

    id_to_box = {}
    for r, c in zip(row_ind, col_ind):
        oid = object_ids[r]
        id_to_box[oid] = tuple(boxes[c])

    return id_to_box


def restore_track_id(tracker, new_id, old_id, logged_ids, id_to_label, id_retry_count, id_to_box, id_to_clean_crop, last_known_crop):
    """
    Renames a newly assigned track ID back to a historical ID (self-healing IDs).
    """
    if old_id == new_id:
        return
    
    # 1. Rename in tracker
    tracker.rename_object(new_id, old_id)

    # If the new_id was the last one registered, reclaim it by decrementing the tracker's counter
    if new_id == tracker.nextObjectID - 1:
        tracker.nextObjectID = new_id
    
    # 2. Rename in main.py states
    if new_id in logged_ids:
        logged_ids.remove(new_id)
    logged_ids.add(old_id)

    if new_id in id_to_label:
        id_to_label[old_id] = id_to_label.pop(new_id)
    if new_id in id_retry_count:
        id_retry_count[old_id] = id_retry_count.pop(new_id)
    if new_id in id_to_box:
        id_to_box[old_id] = id_to_box.pop(new_id)
    if new_id in id_to_clean_crop:
        id_to_clean_crop[old_id] = id_to_clean_crop.pop(new_id)
    if new_id in last_known_crop:
        last_known_crop[old_id] = last_known_crop.pop(new_id)


def main():
    """Main function — wrapped in a function + __main__ guard so that
    importing this module doesn't accidentally trigger the video loop."""

    # ── 1. Create output directories ──────────────────────────────────
    os.makedirs("saved_faces", exist_ok=True)
    os.makedirs("output_video", exist_ok=True)
    os.makedirs("known_faces", exist_ok=True)
    CSV_PATH = "attendance.csv"

    # ── 2. Initialize face detector ───────────────────────────────────
    detector = FaceDetector(model_path="yolov8n-face.pt", conf_threshold=0.6)

    # ── 3. Initialize centroid tracker ────────────────────────────────
    # maxDisappeared=150 (~5s at 30 FPS) — much more patient than before.
    # Frame-skip awareness built into tracker.update(is_detection_frame=...).
    tracker = CentroidTracker(maxDisappeared=150, maxDistance=120, velocitySmoothing=0.4)

    # ── 4. Initialize face recognizer ─────────────────────────────────
    # tolerance=0.65, debug=True (prints distances to console for tuning),
    # use_mtcnn=True (aligns reference images at startup for better embeddings)
    recognizer = FaceRecognizer(
        known_faces_dir="known_faces",
        tolerance=0.65,
        min_gap=0.08,
        use_mtcnn=True,
        debug=True
    )

    if recognizer.is_available():
        print(f"[Main] Face recognition ACTIVE — {recognizer.num_known()} known face(s) loaded.")
        if recognizer.num_known() == 0:
            print("[Main] ⚠️  WARNING: known_faces/ is EMPTY — every face will be 'Unknown'.")
            print("[Main]   → Add clear photos to known_faces/YourName/ and restart.")
            print("[Main]   → Or press C while a face is detected to capture a clean reference.")
    else:
        print("[Main] Face recognition INACTIVE — install facenet-pytorch to enable.")

    # ── 5. Open video source ──────────────────────────────────────────
    # cap = cv2.VideoCapture(0)
    video_path = "video.mp4"  
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source.")

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── 6. Initialize VideoWriter ─────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video/output.mp4', fourcc, 20.0,
                          (frame_width, frame_height))

    # ── 7. Setup resizable display window ─────────────────────────────
    window_name = "Face Detection & Attendance"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    aspect_ratio = frame_width / frame_height
    max_w, max_h = 1280, 720
    if frame_width > max_w or frame_height > max_h:
        if aspect_ratio > (max_w / max_h):
            win_width, win_height = max_w, int(max_w / aspect_ratio)
        else:
            win_height, win_width = max_h, int(max_h * aspect_ratio)
    else:
        win_width, win_height = frame_width, frame_height

    cv2.resizeWindow(window_name, win_width, win_height)

    # ── 8. Initialize CSV with header ─────────────────────────────────
    with open(CSV_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['person_id', 'name', 'detection_time', 'saved_image_path'])

    # ── 9. Start background I/O thread ────────────────────────────────
    io_queue = queue.Queue()
    io_thread = threading.Thread(
        target=io_worker,
        args=(io_queue, CSV_PATH),
        daemon=True,
        name="IO-Worker"
    )
    io_thread.start()
    print("[Main] Background I/O thread started.")

    # ── 10. Tracking state ────────────────────────────────────────────
    logged_ids = set()          # IDs already processed
    logged_names = set()        # Known names already sent to CSV (to prevent duplicates)
    csv_logged_ids = set()      # Track IDs already written to CSV
    name_to_first_id = {}       # {name: first_objectID} to heal track IDs of returning people
    id_to_label = {}            # {objectID: str} — name or "Unknown"
    id_retry_count = {}         # {objectID: int} — retry attempts for Unknown IDs
    last_boxes = []             # Last YOLO boxes (reused on skipped frames)
    id_to_box = {}              # Persisted across frames (not rebuilt on skip)
    id_to_clean_crop = {}       # {objectID: ndarray} — latest clean crop per ID
    last_known_crop = {}        # {objectID: ndarray} — survives across frames, for re-ID
    frame_count = 0
    MAX_RETRIES = 15            # More retries since skip-frames no longer double-count

    # Re-ID cache: {objectID: {'label': str, 'embedding': tensor, 'frames_left': int}}
    reid_cache = {}

    # Stats for overlay
    known_count = 0
    unknown_count = 0

    # ── Registration state ─────────────────────────────────────────────
    registration_active = False
    pending_register_ids = []       # Queue of Unknown IDs waiting for registration
    pending_register_total = 0      # Total unknowns when R was pressed (for HUD)
    registration_result_queue = queue.Queue()

    print(f"[Main] Starting pipeline (SKIP_FRAMES={SKIP_FRAMES})...")
    print("[Main] Keys: Q=Quit  R=Register Unknown  C=Capture Clean Reference")

    last_frame = None          # Keep last valid frame for freeze-on-end
    video_ended = False         # Flag: video source exhausted (freeze last frame)

    # ── Main loop ─────────────────────────────────────────────────────
    while True:
        if not video_ended:
            ret, frame = cap.read()
            if not ret:
                if last_frame is not None:
                    video_ended = True
                    frame = last_frame.copy()
                    print("[Info] Video ended — frozen on last frame. Press Q to quit.")
                else:
                    print("[Info] Video ended or frame read failed. Exiting.")
                    break
            else:
                last_frame = frame.copy()

        start_time = time.time()
        frame_count += 1

        # ── When video ended: freeze on last frame, skip detection/tracking,
        #    but keep processing registration dialogs and key presses ──────
        if video_ended:
            frame = last_frame.copy()

        # ── A–F only run while video is active ────────────────────────
        if not video_ended:
            # ── A. Face Detection (with frame skipping) ───────────────────
            # BUG FIX: On skipped frames, pass last_boxes (not []) to the tracker
            # and mark is_detection_frame=False so disappeared counters don't tick.
            # This prevents the 2x acceleration of deregistration that caused new
            # IDs on every hide/show of face.
            is_detection_frame = (frame_count % SKIP_FRAMES == 0)
            if is_detection_frame:
                boxes = detector.detect(frame)
                last_boxes = boxes
            else:
                boxes = last_boxes  # Reuse last detections — tracker won't penalise

            # ── B. Update tracker ─────────────────────────────────────────
            # Pass is_detection_frame so tracker only increments disappeared on
            # real detection frames where face was actually not seen.
            objects = tracker.update(boxes, is_detection_frame=is_detection_frame)

            # Tick down re-ID cache counters
            for oid in list(reid_cache.keys()):
                reid_cache[oid]['frames_left'] -= 1
                if reid_cache[oid]['frames_left'] <= 0:
                    del reid_cache[oid]

            # ── C. Build ID-to-box mapping (Hungarian 1:1 assignment) ─────
            # BUG FIX: Replaced greedy nearest-centroid with Hungarian algorithm.
            # This guarantees each box goes to exactly ONE object ID.
            # Only rebuild on detection frames (boxes changed); reuse otherwise.
            if is_detection_frame and boxes:
                id_to_box = build_id_to_box_hungarian(objects, boxes)
            elif not boxes:
                # No boxes this frame — clear stale mappings for deregistered IDs
                id_to_box = {oid: b for oid, b in id_to_box.items() if oid in objects}

            # ── D. Extract CLEAN face crops BEFORE any drawing ────────────
            # BUG FIX: Previously crops were extracted AFTER drawing centroid dots
            # and text labels, which burned overlaid text into the face crop and
            # corrupted FaceNet embeddings. Now we extract from the raw frame first.
            id_to_clean_crop = {}
            for objectID in objects:
                if objectID in id_to_box:
                    x1, y1, x2, y2 = id_to_box[objectID]
                    x1 = max(0, int(x1)); y1 = max(0, int(y1))
                    x2 = min(frame_width, int(x2)); y2 = min(frame_height, int(y2))
                    crop = frame[y1:y2, x1:x2].copy()
                    if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                        id_to_clean_crop[objectID] = crop
                        last_known_crop[objectID] = crop  # Update persistent crop cache

            # ── E. Per-object actions ─────────────────────────────────────
            for objectID, (cx, cy) in list(objects.items()):

                # ── New person: recognize + log ───────────────────────────
                if objectID not in logged_ids:
                    logged_ids.add(objectID)
                    id_retry_count[objectID] = 0

                    # Re-ID check: did this face recently leave and come back?
                    # Compare new face crop against deregistered embeddings.
                    name = None
                    if objectID in id_to_clean_crop and reid_cache:
                        try:
                            import torch
                            query_emb = recognizer._get_embedding(
                                id_to_clean_crop[objectID], use_mtcnn_align=False
                            )
                            best_reid_id = None
                            best_reid_dist = float('inf')
                            for cached_oid, cached in reid_cache.items():
                                cached_emb = cached.get('embedding')
                                if cached_emb is None:
                                    continue
                                d = float((1.0 - torch.dot(query_emb, cached_emb)).item())
                                if d < best_reid_dist:
                                    best_reid_dist = d
                                    best_reid_id = cached_oid
                                    best_reid_label = cached['label']

                            if best_reid_id is not None and best_reid_dist <= REID_TOLERANCE:
                                # Issue #2: Duplicate Name Guard
                                # Check: is this name already assigned to another ACTIVE, VISIBLE tracked face?
                                is_dup = False
                                for other_id, other_label in id_to_label.items():
                                    if other_label == best_reid_label and other_id != objectID and other_id in objects:
                                        if tracker.disappeared.get(other_id, 0) <= 1:
                                            is_dup = True
                                            break
                                
                                if not is_dup:
                                    name = best_reid_label
                                    # Remove from cache — successfully re-identified
                                    del reid_cache[best_reid_id]
                                    print(f"[ReID] ID {objectID} ← re-identified as '{name}' "
                                          f"(dist={best_reid_dist:.4f}, was ID {best_reid_id})")
                                    
                                    # Clean up the stale missing ID that had this name
                                    for other_id, other_label in list(id_to_label.items()):
                                        if other_label == name and other_id != objectID and other_id in objects:
                                            if tracker.disappeared.get(other_id, 0) > 1:
                                                print(f"[Main] Deregistering stale missing ID {other_id} ('{name}') since it reappeared as ID {objectID}")
                                                tracker.deregister(other_id)
                                    
                                    # Heal the ID: Rename new_id back to best_reid_id (old_id)
                                    if best_reid_id not in objects:
                                        print(f"[Main] Healing track ID: ID {objectID} → ID {best_reid_id} (via Re-ID)")
                                        restore_track_id(tracker, objectID, best_reid_id, logged_ids, id_to_label, id_retry_count, id_to_box, id_to_clean_crop, last_known_crop)
                                        objectID = best_reid_id
                                else:
                                    print(f"[ReID] ID {objectID} matched '{best_reid_label}' but rejected (already in frame)")
                        except Exception as e:
                            print(f"[ReID] Error: {e}")

                    # If re-ID didn't find a match, run normal recognition
                    if name is None:
                        face_crop = id_to_clean_crop.get(objectID)
                        if face_crop is not None:
                            name = recognizer.recognize(face_crop)
                        else:
                            name = "Unknown"

                    # Issue #2: Duplicate Name Guard
                    if name != "Unknown":
                        is_dup = False
                        for other_id, other_label in id_to_label.items():
                            if other_label == name and other_id != objectID and other_id in objects:
                                if tracker.disappeared.get(other_id, 0) <= 1:
                                    is_dup = True
                                    break
                        
                        if is_dup:
                            print(f"[Tracker] ID {objectID} recognized as '{name}' but rejected (already assigned to active ID {other_id})")
                            name = "Unknown"
                        else:
                            # Clean up any stale missing IDs that had this name
                            for other_id, other_label in list(id_to_label.items()):
                                if other_label == name and other_id != objectID and other_id in objects:
                                    if tracker.disappeared.get(other_id, 0) > 1:
                                        print(f"[Main] Deregistering stale missing ID {other_id} ('{name}') since it appeared as ID {objectID}")
                                        tracker.deregister(other_id)
                            
                            # Heal the ID if we have a historical ID for this name
                            if name in name_to_first_id:
                                old_id = name_to_first_id[name]
                                if old_id != objectID and old_id not in objects:
                                    print(f"[Main] Healing track ID: ID {objectID} → ID {old_id} (name: '{name}')")
                                    restore_track_id(tracker, objectID, old_id, logged_ids, id_to_label, id_retry_count, id_to_box, id_to_clean_crop, last_known_crop)
                                    objectID = old_id
                            else:
                                # Store the first ID for this known person
                                name_to_first_id[name] = objectID

                    id_to_label[objectID] = name
                    img_path = f"saved_faces/person_{objectID}.jpg"

                    # Update stats counters
                    if name != "Unknown":
                        known_count += 1
                        print(f"[Tracker] ID {objectID} → KNOWN: {name}")
                    else:
                        unknown_count += 1
                        print(f"[Tracker] ID {objectID} → Unknown (will retry up to {MAX_RETRIES}x)")

                    # Dispatch I/O task — clean crop, no overlays
                    # Only log to CSV initially if it is a known name and not logged yet.
                    # Unknown IDs are delayed until retries are exhausted or they are deregistered.
                    if name != "Unknown" and name not in logged_names:
                        logged_names.add(name)
                        csv_logged_ids.add(objectID)
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        io_queue.put({
                            'person_id': objectID,
                            'name': name,
                            'timestamp': timestamp,
                            'img_path': img_path,
                            'face_crop': id_to_clean_crop.get(objectID)
                        })

                # ── Re-recognition retry for Unknown IDs ──────────────────
                # Only retry on detection frames to avoid spamming FaceNet
                elif (id_to_label.get(objectID) == "Unknown"
                      and id_retry_count.get(objectID, 0) < MAX_RETRIES
                      and objectID in id_to_clean_crop
                      and is_detection_frame):

                    id_retry_count[objectID] = id_retry_count.get(objectID, 0) + 1
                    retry_crop = id_to_clean_crop[objectID]

                    retry_name = recognizer.recognize(retry_crop)
                    if retry_name != "Unknown":
                        # Issue #2: Duplicate Name Guard
                        is_dup = False
                        for other_id, other_label in id_to_label.items():
                            if other_label == retry_name and other_id != objectID and other_id in objects:
                                if tracker.disappeared.get(other_id, 0) <= 1:
                                    is_dup = True
                                    break
                        
                        if not is_dup:
                            id_to_label[objectID] = retry_name
                            unknown_count = max(0, unknown_count - 1)
                            known_count += 1
                            print(f"[Tracker] ID {objectID} → Re-identified: '{retry_name}' "
                                  f"(retry {id_retry_count[objectID]})")
                            
                            # Clean up any stale missing IDs that had this name
                            for other_id, other_label in list(id_to_label.items()):
                                if other_label == retry_name and other_id != objectID and other_id in objects:
                                    if tracker.disappeared.get(other_id, 0) > 1:
                                        print(f"[Main] Deregistering stale missing ID {other_id} ('{retry_name}') since it reappeared as ID {objectID}")
                                        tracker.deregister(other_id)
                            
                            # Heal the ID if we have a historical ID for this name
                            if retry_name in name_to_first_id:
                                old_id = name_to_first_id[retry_name]
                                if old_id != objectID and old_id not in objects:
                                    print(f"[Main] Healing track ID: ID {objectID} → ID {old_id} (name: '{retry_name}')")
                                    restore_track_id(tracker, objectID, old_id, logged_ids, id_to_label, id_retry_count, id_to_box, id_to_clean_crop, last_known_crop)
                                    objectID = old_id
                            else:
                                name_to_first_id[retry_name] = objectID

                            # Only log the re-identification to CSV if this known name hasn't been logged yet
                            if retry_name not in logged_names:
                                logged_names.add(retry_name)
                                csv_logged_ids.add(objectID)
                                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                img_path = f"saved_faces/person_{objectID}.jpg"
                                io_queue.put({
                                    'person_id': objectID,
                                    'name': retry_name,
                                    'timestamp': timestamp,
                                    'img_path': img_path,
                                    'face_crop': retry_crop
                                })
                            # Clean up any stale missing IDs that had this name
                            for other_id, other_label in list(id_to_label.items()):
                                if other_label == retry_name and other_id != objectID and other_id in objects:
                                    if tracker.disappeared.get(other_id, 0) > 1:
                                        print(f"[Main] Deregistering stale missing ID {other_id} ('{retry_name}') since it reappeared as ID {objectID}")
                                        tracker.deregister(other_id)
                        else:
                            print(f"[Tracker] ID {objectID} retry recognized as '{retry_name}' but rejected (already assigned)")

                    # If retries are exhausted and it is still Unknown, commit it to CSV
                    if id_to_label.get(objectID) == "Unknown" and id_retry_count[objectID] == MAX_RETRIES:
                        if objectID not in csv_logged_ids:
                            csv_logged_ids.add(objectID)
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            img_path = f"saved_faces/person_{objectID}.jpg"
                            io_queue.put({
                                'person_id': objectID,
                                'name': "Unknown",
                                'timestamp': timestamp,
                                'img_path': img_path,
                                'face_crop': retry_crop
                            })
                            print(f"[Tracker] ID {objectID} retries exhausted. Logged to CSV as Unknown.")

            # ── F. Cache embeddings for deregistered IDs ──────────────────
            # Before the next tracker.update() call, detect which IDs were just
            # deregistered by finding IDs in id_to_label not in objects.
            for oid in list(id_to_label.keys()):
                if oid not in objects and oid not in reid_cache:
                    # This ID was just deregistered — cache its label + embedding
                    label = id_to_label[oid]

                    # If they were still Unknown and not logged to CSV yet, log them now
                    if label == "Unknown" and oid not in csv_logged_ids:
                        csv_logged_ids.add(oid)
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        img_path = f"saved_faces/person_{oid}.jpg"
                        io_queue.put({
                            'person_id': oid,
                            'name': "Unknown",
                            'timestamp': timestamp,
                            'img_path': img_path,
                            'face_crop': last_known_crop.get(oid)
                        })
                        print(f"[Tracker] ID {oid} deregistered before exhausting retries. Logged to CSV as Unknown.")

                    emb = None
                    try:
                        crop = last_known_crop.get(oid)
                        if crop is not None:
                            emb = recognizer._get_embedding(crop, use_mtcnn_align=False)
                    except Exception:
                        pass
                    reid_cache[oid] = {
                        'label': label,
                        'embedding': emb,
                        'frames_left': REID_CACHE_FRAMES
                    }
                    # Clean up memory leak (Issue #5)
                    if oid in id_to_label:
                        del id_to_label[oid]
                    if oid in id_retry_count:
                        del id_retry_count[oid]
                    if oid in last_known_crop:
                        del last_known_crop[oid]
                    if oid in csv_logged_ids:
                        csv_logged_ids.remove(oid)

        # ── G. Poll registration result queue (non-blocking) ──────────
        if registration_active:
            try:
                reg_result = registration_result_queue.get_nowait()

                if reg_result['action'] == 'register':
                    reg_name = reg_result['name']
                    reg_id   = reg_result['object_id']
                    reg_crop = reg_result['face_crop']

                    success = recognizer.register_new_face(reg_name, reg_crop)
                    if success:
                        old_label = id_to_label.get(reg_id, "Unknown")

                        if reg_id not in objects:
                            print(f"[Main] WARNING: ID {reg_id} no longer tracked; "
                                  "face saved to known_faces/ for future runs.")
                        else:
                            id_to_label[reg_id] = reg_name

                        if old_label == "Unknown":
                            unknown_count = max(0, unknown_count - 1)
                        known_count += 1
                        id_retry_count[reg_id] = MAX_RETRIES  # Stop retrying

                        if reg_name not in name_to_first_id:
                            name_to_first_id[reg_name] = reg_id

                        # Only write manual registration to CSV if this name hasn't been logged yet
                        if reg_name not in logged_names:
                            logged_names.add(reg_name)
                            csv_logged_ids.add(reg_id)
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            img_path  = f"saved_faces/person_{reg_id}.jpg"
                            io_queue.put({
                                'person_id': reg_id,
                                'name':      reg_name,
                                'timestamp': timestamp,
                                'img_path':  img_path,
                                'face_crop': reg_crop
                            })
                        print(f"[Main] ID {reg_id} registered as '{reg_name}' — live update applied")
                    else:
                        print(f"[Main] Registration FAILED for ID {reg_id}")

                elif reg_result['action'] == 'cancel':
                    print(f"[Main] Registration cancelled for ID {reg_result['object_id']}")

                # ── Auto-open next dialog from queue ──────────────────
                # After processing one result, check if more unknowns remain
                while pending_register_ids:
                    next_id = pending_register_ids.pop(0)
                    # Verify this ID is still tracked and still Unknown
                    if (next_id in objects
                            and id_to_label.get(next_id) == "Unknown"
                            and next_id in id_to_box):
                        crop_a = id_to_clean_crop.get(next_id)
                        reg_crop = crop_a if crop_a is not None else last_known_crop.get(next_id)
                        if reg_crop is not None and reg_crop.shape[0] >= 20 and reg_crop.shape[1] >= 20:
                            launch_registration_dialog(
                                reg_crop, next_id, registration_result_queue
                            )
                            print(f"[Main] Registration dialog opened for ID {next_id} "
                                  f"({pending_register_total - len(pending_register_ids)}/{pending_register_total})")
                            break
                        else:
                            print(f"[Main] Skipping ID {next_id} — crop too small")
                    else:
                        print(f"[Main] Skipping ID {next_id} — no longer Unknown or not tracked")
                else:
                    # Queue exhausted — all done
                    registration_active = False
                    pending_register_total = 0
                    print(f"[Main] All registration dialogs completed")

            except queue.Empty:
                pass  # Dialog still open — check again next frame

        # ── H. Draw overlays ─────────────────────────────────────────
        # ALL drawing happens AFTER crop extraction (step D) — crops stay clean.
        if not video_ended:
            for objectID, (cx, cy) in objects.items():
                # Skip drawing if the face has been missing/disappeared (Issue: floating boxes on blackout)
                if tracker.disappeared.get(objectID, 0) > 1:
                    continue

                label = id_to_label.get(objectID, "...")
                is_known = (label not in ("Unknown", "..."))
                box_color = (0, 255, 0) if is_known else (0, 0, 255)

                # Centroid dot
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                # ID + name label above centroid
                display_text = f"ID {objectID} | {label}"
                cv2.putText(frame, display_text, (cx - 10, cy - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                # Bounding box + name banner
                if objectID in id_to_box:
                    x1, y1, x2, y2 = id_to_box[objectID]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    banner_y = max(y1 - 25, 0)
                    cv2.rectangle(frame, (x1, banner_y), (x2, y1), box_color, -1)
                    cv2.putText(frame, label, (x1 + 4, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ── I. HUD overlays ───────────────────────────────────────────
        total_count = tracker.nextObjectID
        if video_ended:
            overlay_lines = [
                (f"Total Detected: {total_count}", (10, 30), (255, 255, 255)),
                ("VIDEO ENDED — Press Q to quit", (10, 60), (0, 0, 255)),
                (f"Known: {known_count}  Unknown: {unknown_count}", (10, 90), (0, 200, 255)),
            ]
        else:
            current_count = sum(1 for oid in objects if tracker.disappeared.get(oid, 0) <= 1)
            fps = 1.0 / (time.time() - start_time + 1e-9)
            skip_indicator = "DETECT" if is_detection_frame else "SKIP"
            overlay_lines = [
                (f"Total Detected: {total_count}", (10, 30), (255, 255, 255)),
                (f"In Frame: {current_count}", (10, 60), (0, 255, 0)),
                (f"Known: {known_count}  Unknown: {unknown_count}", (10, 90), (0, 200, 255)),
                (f"FPS: {fps:.1f}  [{skip_indicator}]", (10, 120), (0, 200, 255)),
            ]
        for (text, pos, color) in overlay_lines:
            cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        # Timestamp at bottom
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, ts, (10, frame_height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Registration hint
        if registration_active:
            done_count = pending_register_total - len(pending_register_ids)
            hint_text  = f"Registering {done_count}/{pending_register_total}..."
            hint_color = (0, 200, 255)
        else:
            hint_text  = "R: Register Unknown | C: Capture Reference"
            hint_color = (200, 200, 200)
        cv2.putText(frame, hint_text, (10, frame_height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, hint_color, 1)

        # ── J. Write + display ────────────────────────────────────────
        if not video_ended:
            out.write(frame)
        cv2.imshow(window_name, frame)

        # ── K. Keypress handling ──────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        # ── R: Register ALL Unknown faces (sequential dialogs) ─────────
        elif key == ord('r') and not registration_active:
            candidates = [
                oid for oid, lbl in id_to_label.items()
                if lbl == "Unknown" and oid in id_to_box and oid in objects
            ]
            if candidates:
                # Sort by distance to center (nearest first)
                frame_cx = frame_width  // 2
                frame_cy = frame_height // 2

                def dist_to_center(oid):
                    x1, y1, x2, y2 = id_to_box[oid]
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    return ((cx - frame_cx) ** 2 + (cy - frame_cy) ** 2) ** 0.5

                candidates.sort(key=dist_to_center)
                pending_register_ids = list(candidates)
                pending_register_total = len(pending_register_ids)
                print(f"[Main] Queued {pending_register_total} unknown face(s) for registration")

                # Open the first dialog immediately
                first_id = pending_register_ids.pop(0)
                crop_a = id_to_clean_crop.get(first_id)
                reg_crop = crop_a if crop_a is not None else last_known_crop.get(first_id)

                if reg_crop is None or reg_crop.shape[0] < 20 or reg_crop.shape[1] < 20:
                    print(f"[Main] Face crop too small to register for ID {first_id}")
                    pending_register_ids = []
                    pending_register_total = 0
                else:
                    registration_active = True
                    launch_registration_dialog(
                        reg_crop, first_id, registration_result_queue
                    )
                    print(f"[Main] Registration dialog opened for ID {first_id} "
                          f"(1/{pending_register_total})")
            else:
                print("[Main] No unknown faces to register")

        # ── C: Capture a clean reference photo for known_faces/ ───────
        # Saves the nearest face crop as a reference WITHOUT any overlay text.
        # Use this to build multi-image reference sets for better accuracy.
        elif key == ord('c'):
            # Find any tracked face with a clean crop (prefer Unknown)
            candidates = [
                oid for oid in id_to_clean_crop
                if oid in objects and oid in id_to_box
            ]
            # Prefer Unknown first, then any face
            unknown_candidates = [o for o in candidates
                                   if id_to_label.get(o) == "Unknown"]
            target_ids = unknown_candidates if unknown_candidates else candidates

            if target_ids:
                frame_cx = frame_width  // 2
                frame_cy = frame_height // 2

                def dist_c(oid):
                    x1, y1, x2, y2 = id_to_box[oid]
                    return ((((x1+x2)//2) - frame_cx)**2 +
                            (((y1+y2)//2) - frame_cy)**2) ** 0.5

                target_id = min(target_ids, key=dist_c)
                clean_crop = id_to_clean_crop[target_id]
                label = id_to_label.get(target_id, "Unknown")

                # Save to a temp folder for the user to inspect + rename
                capture_dir = os.path.join("known_faces", "_captures")
                os.makedirs(capture_dir, exist_ok=True)
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                cap_path = os.path.join(capture_dir, f"capture_{ts_str}_ID{target_id}.jpg")
                cv2.imwrite(cap_path, clean_crop)
                print(f"[Main] Captured clean reference for ID {target_id} "
                      f"(label='{label}') → {cap_path}")
                print(f"[Main]   → Move this file into known_faces/YourName/ "
                      f"and restart, or press R to register it live.")
            else:
                print("[Main] No faces with clean crops available to capture")

    # ── Cleanup ───────────────────────────────────────────────────────
    io_queue.put(None)      # Sentinel → stop I/O thread
    io_thread.join(timeout=5.0)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n[Done] Total unique faces detected: {tracker.nextObjectID}")
    print(f"[Done]   Known: {known_count}  |  Unknown: {unknown_count}")
    print(f"[Done] Attendance log: {CSV_PATH}")
    print(f"[Done] Output video: output_video/output.mp4")


if __name__ == "__main__":
    main()
