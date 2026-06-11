"""
detector.py — Face Detection Engine using YOLOv8

This module wraps the Ultralytics YOLOv8 API into a clean class that:
  1. Loads a pretrained YOLOv8 face model (yolov8n-face.pt)
  2. Runs inference on a single BGR video frame
  3. Filters out false-positive detections (too small, too low confidence)
  4. Returns a list of bounding-box tuples for every valid detected face

Design decision — Separation of Concerns:
  The detector ONLY returns coordinates. It does NOT draw on the frame.
  Drawing is handled by main.py so that detector stays reusable and testable.

Why YOLOv8 over Haar Cascade?
  Haar Cascade uses hand-engineered features and struggles with rotated/occluded
  faces. YOLOv8 is a deep CNN that processes the entire image in ONE forward pass
  (grid → cell predictions → NMS), achieving much higher accuracy at 30-60+ FPS
  on a GPU.

False-Positive Mitigation:
  Three layers of filtering prevent phantom detections:
    1. conf_threshold=0.6 — YOLO's internal NMS rejects low-confidence boxes.
       Raised from 0.5 to reduce false positives on hands/background objects.
    2. iou_threshold=0.4 — YOLO's Non-Maximum Suppression merges overlapping
       boxes with IoU > 0.4. This prevents two boxes for the same face.
    3. min_box_area=1600 — Post-detection filter rejects any box smaller than
       40×40 pixels (1600 px²). Eliminates tiny noise detections that are too
       small to be real faces at any reasonable distance from the camera.
"""

import torch
from ultralytics import YOLO


class FaceDetector:
    def __init__(self, model_path="yolov8n-face.pt", conf_threshold=0.6,
                 iou_threshold=0.4, min_box_area=1600, device=None):
        """
        Parameters
        ----------
        model_path : str
            Path to the YOLOv8 weights file. We use yolov8n-face.pt (nano variant
            trained on WIDERFACE) for the best speed/accuracy tradeoff on webcam.
        conf_threshold : float
            Minimum confidence score (0-1) to accept a detection.
            Too low → false positives (background as face).
            Too high → misses real faces at distance/angles.
            Raised from 0.5 → 0.6 to filter phantom detections (hands, walls,
            reflections) that were creating spurious tracker IDs.
        iou_threshold : float
            IoU (Intersection over Union) threshold for Non-Maximum Suppression.
            When two detected boxes overlap by more than this fraction, only the
            higher-confidence one is kept. Prevents multiple boxes for the same
            face — which was causing duplicate IDs in the tracker.
            Lower value = more aggressive merging. 0.4 is standard.
        min_box_area : int
            Minimum bounding box area in pixels (width × height) to accept.
            Any detection smaller than this is discarded as a false positive.
            Default 1600 = 40×40 pixels. Real faces at webcam resolution are
            typically 80×80+. This catches ghost detections like person_3.jpg
            (954 bytes, blurry blob that YOLO misidentified as a face).
        device : str or None
            Force a device ('cuda' or 'cpu'). If None, auto-detects GPU via
            torch.cuda.is_available() — this lets the same code run on machines
            with or without an NVIDIA GPU.
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.min_box_area = min_box_area

        # Auto-detect GPU: CUDA gives 5-10x faster inference than CPU
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        print(f"[FaceDetector] Loaded '{model_path}' on {self.device}")

    def detect(self, frame):
        """
        Run YOLOv8 inference on a single BGR frame (NumPy array).

        Pipeline:
          1. YOLO forward pass → raw predictions
          2. Internal NMS with conf_threshold and iou_threshold
          3. Post-filter: reject boxes with area < min_box_area
          4. Convert coordinates to Python ints (required by OpenCV)

        Returns
        -------
        list of (x1, y1, x2, y2) : int tuples
            Each tuple is a bounding box in 'xyxy' format:
              (x1, y1) = top-left corner
              (x2, y2) = bottom-right corner
            Coordinates are Python ints because OpenCV drawing functions
            (cv2.rectangle, etc.) require native ints, not PyTorch tensors.

        Empty list if no faces detected above thresholds.
        """
        # conf= and iou= tell YOLO to discard detections during NMS internally.
        # verbose=False suppresses per-frame console spam.
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,     # NMS IoU — prevents duplicate boxes
            device=self.device,
            verbose=False
        )

        boxes = []
        for result in results:
            # result.boxes contains all surviving detections for this frame
            # .xyxy  → tensor of [x1, y1, x2, y2] coordinates
            # .conf  → tensor of confidence scores (float 0-1)
            # .cls   → tensor of class IDs (for yolov8n-face, class 0 = face)
            for box in result.boxes:
                # Convert PyTorch tensors → Python ints for OpenCV compatibility
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # ── Post-filter: minimum box area ──────────────────────────
                # Reject tiny detections that are almost certainly false positives.
                # A 40×40 pixel box (1600 px²) is too small to be a real face
                # at any reasonable webcam distance. These are typically noise:
                # skin-colored patches, fingers, reflections, etc.
                box_area = (x2 - x1) * (y2 - y1)
                if box_area < self.min_box_area:
                    continue  # Skip this detection — too small to be a face

                boxes.append((x1, y1, x2, y2))

                # NOTE: If using yolov8n.pt (general COCO weights) instead of
                # face-specific weights, uncomment below to filter for persons:
                # cls = int(box.cls[0])
                # if cls != 0: continue  # 0 = 'person' in COCO dataset

        return boxes  # Empty list if no faces detected above thresholds

