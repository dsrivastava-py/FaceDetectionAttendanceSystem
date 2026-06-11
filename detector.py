"""
detector.py — Face Detection Engine using YOLOv8

This module wraps the Ultralytics YOLOv8 API into a clean class that:
  1. Loads a pretrained YOLOv8 face model (yolov8n-face.pt)
  2. Runs inference on a single BGR video frame
  3. Returns a list of bounding-box tuples for every detected face

Design decision — Separation of Concerns:
  The detector ONLY returns coordinates. It does NOT draw on the frame.
  Drawing is handled by main.py so that detector stays reusable and testable.

Why YOLOv8 over Haar Cascade?
  Haar Cascade uses hand-engineered features and struggles with rotated/occluded
  faces. YOLOv8 is a deep CNN that processes the entire image in ONE forward pass
  (grid → cell predictions → NMS), achieving much higher accuracy at 30-60+ FPS
  on a GPU.
"""

import torch
from ultralytics import YOLO


class FaceDetector:
    def __init__(self, model_path="yolov8n-face.pt", conf_threshold=0.5, device=None):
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
            Sweet spot for webcam: 0.4–0.6.
        device : str or None
            Force a device ('cuda' or 'cpu'). If None, auto-detects GPU via
            torch.cuda.is_available() — this lets the same code run on machines
            with or without an NVIDIA GPU.
        """
        self.conf_threshold = conf_threshold
        # Auto-detect GPU: CUDA gives 5-10x faster inference than CPU
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        print(f"[FaceDetector] Loaded '{model_path}' on {self.device}")

    def detect(self, frame):
        """
        Run YOLOv8 inference on a single BGR frame (NumPy array).

        Returns
        -------
        list of (x1, y1, x2, y2) : int tuples
            Each tuple is a bounding box in 'xyxy' format:
              (x1, y1) = top-left corner
              (x2, y2) = bottom-right corner
            Coordinates are converted to Python ints because OpenCV drawing
            functions (cv2.rectangle, etc.) require native ints, not PyTorch
            tensors. Forgetting this conversion is a common bug (Bug #1).
        """
        # conf= tells YOLO to discard any detection below this threshold
        # internally (during Non-Maximum Suppression), so we don't need to
        # filter again manually.
        # verbose=False suppresses per-frame console output.
        results = self.model(frame, conf=self.conf_threshold, device=self.device, verbose=False)

        boxes = []
        for result in results:
            # result.boxes contains all detections for this frame
            # .xyxy  → tensor of [x1, y1, x2, y2] coordinates
            # .conf  → tensor of confidence scores (float 0-1)
            # .cls   → tensor of class IDs (for yolov8n-face, class 0 = face)
            for box in result.boxes:
                # Convert PyTorch tensors → Python ints for OpenCV compatibility
                x1, y1, x2, y2 = box.xyxy[0]
                boxes.append((int(x1), int(y1), int(x2), int(y2)))

                # NOTE: If using yolov8n.pt (general COCO weights) instead of
                # face-specific weights, uncomment below to filter for persons:
                # cls = int(box.cls[0])
                # if cls != 0: continue  # 0 = 'person' in COCO dataset

        return boxes  # Empty list if no faces detected
