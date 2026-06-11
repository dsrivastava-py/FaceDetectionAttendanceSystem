# Face Detection & Attendance Counter

Real-time face detection and attendance tracking using YOLOv8 + OpenCV + Centroid Tracking + Face Recognition.

## Features

### Core Features
- Real-time face detection from webcam/video via YOLOv8n
- Unique face tracking with persistent integer IDs (Centroid Tracker with velocity prediction)
- Attendance CSV: `person_id`, `name`, `detection_time`, `saved_image_path`
- Saved face JPG crops per unique individual
- FPS display, timestamp overlay, current + total count overlay
- GPU-accelerated inference via CUDA
- Full session recorded to `output_video/output.mp4`

### Bonus Features
- **Face Tracking with Velocity Prediction**: CentroidTracker now estimates each face's velocity (dx, dy) using exponential moving average. On frame-skipped frames, positions are predicted from velocity — reducing false deregistrations for fast-moving faces.
- **Hungarian Matching**: Replaced greedy nearest-centroid matching with the Hungarian algorithm (`linear_sum_assignment`) for globally optimal multi-object tracking, preventing ID swaps when faces cross paths.
- **Interactive Registration**: Press `R` to open a PyQt5 dialog and register all currently "Unknown" faces on screen sequentially without restarting the app.
- **End-of-Video Freeze**: If the video source ends, the app freezes on the last frame to allow you to finish registering any pending faces. Press `Q` to exit.
- **Unknown vs Known Face Handling**: Drop reference photos into `known_faces/`. Detected faces are matched against the database. Green box = known person (name shown). Red box = Unknown.
- **Multi-face Handling Optimization**: Two strategies applied simultaneously:
  1. **Frame Skipping**: YOLO runs every `SKIP_FRAMES` frames (default=2), halving GPU load. Tracker uses velocity prediction on skipped frames.
  2. **Background I/O Thread**: CSV writes and face image saves run in a separate daemon thread via `queue.Queue` — the video loop never blocks on disk I/O.

## Tech Stack
- YOLOv8 (Ultralytics) — object/face detection
- OpenCV — video capture, drawing, video writing
- Centroid Tracker (custom) — multi-object tracking with velocity (Hungarian assignment)
- FaceNet (PyTorch) + MTCNN — highly accurate face recognition and alignment
- PyQt5 — interactive popup dialogs
- Pandas/CSV — attendance logging
- PyTorch (CUDA) — GPU acceleration
- threading + queue — background I/O

## Setup

### 1. Basic Setup
```bash
# Python 3.8+ required
pip install -r requirements.txt
```

### 2. Dependencies
All dependencies including PyTorch, OpenCV, PyQt5, and Facenet-PyTorch are handled via `requirements.txt`.
> **Note**: For GPU acceleration, ensure you have the appropriate CUDA toolkit installed for PyTorch.

### 3. Download YOLOv8 face weights
Download `yolov8n-face.pt` from the Lindevs GitHub repo and place in project root.

### 4. Register Known Faces (optional)
Drop reference photos into the `known_faces/` folder:
```
known_faces/
  Alice.jpg
  Bob.jpg
  John_Smith.jpg
```
Filename (without extension) = display name on screen.

### 5. Run
```bash
python main.py
```
Press `q` to quit.

## File Structure
```
face_attendance/
├── main.py              ← Entry point
├── detector.py          ← YOLOv8 face detection
├── tracker.py           ← Centroid tracker with velocity prediction
├── recognizer.py        ← Known vs unknown face recognition
├── attendance.csv       ← Auto-generated
├── requirements.txt
├── README.md
├── known_faces/         ← Drop reference photos here
├── saved_faces/         ← Auto-generated face crops
└── output_video/        ← Auto-generated annotated video
```

## Architecture
```
Webcam/Video → OpenCV VideoCapture
  → [every SKIP_FRAMES] FaceDetector (YOLOv8n) → [(x1,y1,x2,y2), ...]
  → [skipped frames] reuse last boxes + tracker velocity prediction
  → CentroidTracker.update() → {id: (cx,cy), ...}
  → if new ID:
      → FaceRecognizer.recognize(crop) → "Alice" | "Unknown"
      → [background thread] save face crop + log CSV row
  → draw overlays (green box=known, red box=unknown, name label, FPS, stats)
  → VideoWriter.write(frame) → output_video/output.mp4
  → cv2.imshow()
```

## Configuration
Edit constants at the top of `main.py`:
| Constant | Default | Description |
|---|---|---|
| `SKIP_FRAMES` | `2` | Run YOLO every N frames. Higher = faster, less responsive |

Edit `CentroidTracker` init args in `main.py`:
| Parameter | Default | Description |
|---|---|---|
| `maxDisappeared` | `50` | Frames before deregistering a missing face |
| `maxDistance` | `80` | Max pixel distance for centroid matching |
| `velocitySmoothing` | `0.4` | EMA alpha for velocity (0=no velocity, 1=max) |

Edit `FaceRecognizer` init args in `main.py`:
| Parameter | Default | Description |
|---|---|---|
| `tolerance` | `0.55` | Lower = stricter matching (fewer false positives) |

## Controls
- `q` — quit session cleanly

## Output Files
- `attendance.csv` — one row per unique face: `person_id, name, detection_time, saved_image_path`
- `saved_faces/person_N.jpg` — face crop on first detection
- `output_video/output.mp4` — full annotated session recording

## Thankyou!
With Efforts - [Devansh Srivastava](https://www.linkedin.com/in/connectwithdevansh/) 