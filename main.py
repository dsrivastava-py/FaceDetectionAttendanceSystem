"""
main.py — Orchestrator for Face Detection & Attendance Counter

Pipeline per frame:
  1. cap.read()             → grab one BGR NumPy array from webcam/video
  2. [every SKIP_FRAMES]    → detector.detect() runs YOLOv8 inference
     [skipped frames]       → tracker.predict() reuses velocity-predicted positions
  3. tracker.update()       → match boxes to persistent IDs via centroids
  4. For each new ID        → recognizer.recognize() → "Name" or "Unknown"
                           → [background thread] save face crop + append CSV row
  5. Draw overlays          → bounding boxes (green=known, red=unknown), ID+name,
                              FPS, face counts, recognition stats, timestamp
  6. out.write(frame)       → write annotated frame to output video
  7. cv2.imshow()           → display in window
  8. Check 'q' keypress     → break loop to exit cleanly

Multi-face Optimizations:
  - Frame skipping: YOLO runs every SKIP_FRAMES frames (default=2).
    On skipped frames, last known boxes are reused and tracker uses velocity
    prediction — halves inference load with minimal accuracy loss.
  - Background I/O thread: CSV writes and face image saves are offloaded to a
    daemon thread via a queue.Queue. The video loop never blocks on disk I/O.
  - Batch bounding box mapping: id_to_box remapping is vectorized via numpy
    for efficient handling of many simultaneous faces.

Known vs Unknown:
  - FaceRecognizer loads reference images from known_faces/ at startup.
  - On first detection of each new ID, the face crop is matched against known DB.
  - Green box + name label = known person.
  - Red box + "Unknown" label = unrecognized face.
  - Works even if face_recognition is not installed (falls back to "Unknown" all).
"""

import cv2
import numpy as np
import os
import csv
import time
import queue
import threading
from datetime import datetime
from detector import FaceDetector
from tracker import CentroidTracker
from recognizer import FaceRecognizer

# ── Configuration constants ────────────────────────────────────────────────────
# How often to run YOLO inference. 1 = every frame, 2 = every other frame, etc.
# Increasing this reduces CPU/GPU load at the cost of slightly delayed detection.
SKIP_FRAMES = 2


# ── Background I/O Worker ──────────────────────────────────────────────────────
def io_worker(task_queue, csv_path):
    """
    Background daemon thread that handles all disk I/O.

    Pulls tasks off the queue. Each task is a dict:
      { 'type': 'log', 'person_id': int, 'name': str,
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
            # Save face crop image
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


def main():
    """Main function — wrapped in a function + __main__ guard so that
    importing this module doesn't accidentally trigger the video loop."""

    # ── 1. Create output directories ──────────────────────────────────
    os.makedirs("saved_faces", exist_ok=True)
    os.makedirs("output_video", exist_ok=True)
    os.makedirs("known_faces", exist_ok=True)
    CSV_PATH = "attendance.csv"

    # ── 2. Initialize face detector ───────────────────────────────────
    detector = FaceDetector(model_path="yolov8n-face.pt", conf_threshold=0.5)

    # ── 3. Initialize centroid tracker ────────────────────────────────────────────
    # maxDisappeared=50: ~1.5s at 30 FPS before deregistering
    # maxDistance=120: increased from 80 to prevent duplicate IDs when face moves
    #   between detection frames (frame-skip means more movement between matches)
    # velocitySmoothing=0.4: EMA smoothing for velocity prediction
    tracker = CentroidTracker(maxDisappeared=50, maxDistance=120, velocitySmoothing=0.4)

    # ── 4. Initialize face recognizer ─────────────────────────────────
    # Loads known_faces/ at startup; falls back gracefully if lib missing
    recognizer = FaceRecognizer(known_faces_dir="known_faces", tolerance=0.6)

    if recognizer.is_available():
        print(f"[Main] Face recognition ACTIVE — {recognizer.num_known()} known face(s) loaded.")
        if recognizer.num_known() == 0:
            print("[Main] ⚠️  WARNING: known_faces/ is EMPTY — every face will be 'Unknown'.")
            print("[Main]   → Add a clear photo named 'YourName.jpg' to known_faces/ and restart.")
    else:
        print("[Main] Face recognition INACTIVE — install face_recognition to enable.")

    # ── 5. Open video source ──────────────────────────────────────────
    # Switch to VideoCapture(0) for live webcam
    #cap = cv2.VideoCapture(0)
    cap = cv2.VideoCapture("video.mp4")
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source.")

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── 6. Initialize VideoWriter ─────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video/output.mp4', fourcc, 20.0, (frame_width, frame_height))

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
    # New column: 'name' (known person name or "Unknown")
    with open(CSV_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['person_id', 'name', 'detection_time', 'saved_image_path'])

    # ── 9. Start background I/O thread ────────────────────────────────
    io_queue = queue.Queue()
    io_thread = threading.Thread(
        target=io_worker,
        args=(io_queue, CSV_PATH),
        daemon=True,   # Exits automatically when main thread exits
        name="IO-Worker"
    )
    io_thread.start()
    print(f"[Main] Background I/O thread started.")

    # ── 10. Tracking state ────────────────────────────────────────────
    logged_ids = set()          # IDs already sent to CSV
    id_to_label = {}            # {objectID: str} — name or "Unknown"
    id_retry_count = {}         # {objectID: int} — retry attempts for Unknown IDs
    last_boxes = []             # Reused bounding boxes on skipped frames (detection only)
    frame_count = 0             # For frame-skip logic
    MAX_RETRIES = 10            # Max re-recognition attempts for Unknown faces

    # Stats for overlay
    known_count = 0
    unknown_count = 0

    print(f"[Main] Starting pipeline (SKIP_FRAMES={SKIP_FRAMES})...")

    # ── Main loop ─────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Info] Video ended or frame read failed. Exiting.")
            break

        start_time = time.time()
        frame_count += 1

        # ── A. Face Detection (with frame skipping) ───────────────────
        # Run YOLO only on every Nth frame to reduce GPU load.
        # On skipped frames, pass an EMPTY box list so the tracker uses
        # its velocity predictions and increments disappeared counters
        # correctly — passing stale boxes confuses the matching logic.
        if frame_count % SKIP_FRAMES == 0:
            boxes = detector.detect(frame)
            last_boxes = boxes
        else:
            # Skipped frame: let tracker predict from velocity internally.
            # Do NOT pass last_boxes — that would re-match the same boxes
            # twice and can cause ghost duplicate IDs.
            boxes = []

        # ── B. Update tracker ─────────────────────────────────────────
        objects = tracker.update(boxes)

        # ── C. Build ID-to-box mapping (vectorized for multi-face) ────
        # For each tracked centroid, find the nearest bounding box centroid.
        # Using numpy for efficient distance computation with many faces.
        id_to_box = {}
        if boxes and objects:
            # Precompute box centroids as numpy array
            box_arr = np.array(boxes, dtype=float)
            box_cx = (box_arr[:, 0] + box_arr[:, 2]) / 2.0
            box_cy = (box_arr[:, 1] + box_arr[:, 3]) / 2.0
            box_centroids = np.column_stack([box_cx, box_cy])

            for objectID, (cx, cy) in objects.items():
                # Euclidean distance from this tracked centroid to all box centroids
                dists = np.sqrt((box_centroids[:, 0] - cx)**2 +
                                (box_centroids[:, 1] - cy)**2)
                best_idx = int(np.argmin(dists))
                id_to_box[objectID] = tuple(boxes[best_idx])

        # ── D. Per-object actions ─────────────────────────────────────
        for objectID, (cx, cy) in objects.items():

            # Determine label and box color for this ID
            label = id_to_label.get(objectID, "...")   # "..." while pending first recognition
            is_known = (label not in ("Unknown", "..."))
            box_color = (0, 255, 0) if is_known else (0, 0, 255)   # Green=known, Red=unknown

            # Draw centroid dot
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            # Draw ID + name label above centroid
            display_text = f"ID {objectID} | {label}"
            cv2.putText(frame, display_text, (cx - 10, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Draw bounding box (color reflects known/unknown status)
            if objectID in id_to_box:
                x1, y1, x2, y2 = id_to_box[objectID]
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # Draw name banner at top of box
                banner_y = max(y1 - 25, 0)
                cv2.rectangle(frame, (x1, banner_y), (x2, y1), box_color, -1)
                cv2.putText(frame, label, (x1 + 4, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # ── New person: recognize + log ───────────────────────────
            if objectID not in logged_ids:
                logged_ids.add(objectID)
                id_retry_count[objectID] = 0

                # Extract face crop for recognition
                face_crop = None
                img_path = "N/A"
                if objectID in id_to_box:
                    x1, y1, x2, y2 = id_to_box[objectID]
                    # Clamp to frame bounds
                    x1 = max(0, x1); y1 = max(0, y1)
                    x2 = min(frame_width, x2); y2 = min(frame_height, y2)
                    face_crop = frame[y1:y2, x1:x2].copy()
                    img_path = f"saved_faces/person_{objectID}.jpg"

                # Run face recognition
                if face_crop is not None and face_crop.size > 0:
                    name = recognizer.recognize(face_crop)
                else:
                    name = "Unknown"

                id_to_label[objectID] = name

                # Update stats counters
                if name != "Unknown":
                    known_count += 1
                    print(f"[Tracker] ID {objectID} → KNOWN: {name}")
                else:
                    unknown_count += 1
                    print(f"[Tracker] ID {objectID} → Unknown (will retry)")

                # Dispatch I/O task to background thread (non-blocking)
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                io_queue.put({
                    'person_id': objectID,
                    'name': name,
                    'timestamp': timestamp,
                    'img_path': img_path,
                    'face_crop': face_crop
                })

            # ── Re-recognition retry for Unknown IDs ──────────────────
            # If a tracked face was labeled Unknown (e.g., due to blurry
            # first crop), keep retrying on subsequent frames until we
            # either get a match or exhaust MAX_RETRIES attempts.
            elif (id_to_label.get(objectID) == "Unknown"
                  and id_retry_count.get(objectID, 0) < MAX_RETRIES
                  and objectID in id_to_box
                  and frame_count % SKIP_FRAMES == 0):   # Only on detection frames

                id_retry_count[objectID] = id_retry_count.get(objectID, 0) + 1

                x1, y1, x2, y2 = id_to_box[objectID]
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(frame_width, x2); y2 = min(frame_height, y2)
                retry_crop = frame[y1:y2, x1:x2].copy()

                if retry_crop is not None and retry_crop.size > 0:
                    retry_name = recognizer.recognize(retry_crop)
                    if retry_name != "Unknown":
                        # Upgrade from Unknown to a known name
                        old_label = id_to_label[objectID]
                        id_to_label[objectID] = retry_name
                        unknown_count = max(0, unknown_count - 1)
                        known_count += 1
                        print(f"[Tracker] ID {objectID} → Re-identified as KNOWN: {retry_name} "
                              f"(retry {id_retry_count[objectID]})")
                        # Update CSV with corrected name
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        img_path = f"saved_faces/person_{objectID}.jpg"
                        io_queue.put({
                            'person_id': objectID,
                            'name': retry_name,
                            'timestamp': timestamp,
                            'img_path': img_path,
                            'face_crop': retry_crop
                        })

        # ── E. Frame-level overlays ───────────────────────────────────
        total_count = tracker.nextObjectID
        current_count = len(objects)
        fps = 1.0 / (time.time() - start_time + 1e-9)

        # Frame-skip indicator
        is_detection_frame = (frame_count % SKIP_FRAMES == 0)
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

        # ── F. Write + display ────────────────────────────────────────
        out.write(frame)
        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── Cleanup ───────────────────────────────────────────────────────
    # Signal background thread to stop and wait for queue to drain
    io_queue.put(None)      # Sentinel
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
