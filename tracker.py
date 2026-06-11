"""
tracker.py — Centroid-Based Multi-Object Tracker with Velocity Prediction

Solves the core tracking problem: YOLO gives bounding boxes every frame, but
how do you know "box in frame 5" = same person as "box in frame 4"?

Algorithm:
  1. Compute the centroid (center point) of each bounding box
  2. Predict where each tracked centroid WILL be next frame using velocity
     (Kalman-lite: just exponential moving average of displacement)
  3. Compare PREDICTED centroids to new detections via Euclidean distance
  4. Match each existing object to its closest new centroid (Hungarian-style greedy)
  5. Unmatched new centroids → register as NEW person (new unique ID)
  6. Unmatched existing objects → increment 'disappeared' counter
  7. If disappeared count exceeds threshold → deregister (person left the frame)

Enhancement over basic centroid tracking:
  Velocity (vx, vy) is tracked for each object. On frame-skipped frames
  (where YOLO doesn't run), the tracker can still predict positions from velocity,
  preventing false deregistrations during frame skips.

Frame-skip awareness (BUG FIX):
  update() now accepts `is_detection_frame` (default True).
  On skipped frames (is_detection_frame=False), disappeared counters are NOT
  incremented. Only a real YOLO run that found no face should penalise an ID.
  This prevents the 2× deregistration acceleration from SKIP_FRAMES=2.

ID assignment principle:
  - nextObjectID is a global counter that only increments, NEVER resets or reuses
  - Even if a person leaves and returns, they get a new ID (unless re-ID is used)
  - Total unique IDs ever assigned = total attendance count

Why OrderedDict?
  Preserves insertion order so that row/column indices in the distance matrix
  map consistently to object IDs. With a regular dict (Python 3.7+ preserves
  order too), OrderedDict makes the intent explicit.

Why not DeepSORT?
  DeepSORT uses appearance features (ReID CNN) for better matching in crowded
  scenes. For webcam-based attendance with clear faces, centroid tracking is
  simpler, faster, and sufficient. It also demonstrates algorithmic understanding
  in an interview setting.
"""

from collections import OrderedDict
import numpy as np
from scipy.spatial import distance as dist
from scipy.optimize import linear_sum_assignment


class CentroidTracker:
    def __init__(self, maxDisappeared=150, maxDistance=120, velocitySmoothing=0.4):
        """
        Parameters
        ----------
        maxDisappeared : int
            Number of consecutive DETECTION frames a face can be missing before
            it is deregistered.
            - Increased from 50 → 150 to handle real-world occlusions
              (looking down, hand in front of face, brief exits).
            - At 30 FPS with SKIP_FRAMES=1 this is ~5 seconds of patience.
            - With the new skip-aware logic, skipped frames do NOT count against
              this budget, so the effective tolerance is purely about real
              detection misses.
        maxDistance : int
            Maximum pixel distance for a centroid match to be considered valid.
            Set to 120 to handle movement between detection frames while
            staying distinct enough to not confuse two nearby people.
        velocitySmoothing : float
            Exponential moving average factor for velocity. 0 = no velocity
            tracking (pure centroid), 1 = always use last displacement.
            0.4 gives smooth but responsive velocity estimation.
        """
        self.nextObjectID = 0                # Global counter — never decremented
        self.objects = OrderedDict()         # {objectID: (cx, cy)} — active tracks
        self.disappeared = OrderedDict()     # {objectID: int} — frames since last seen
        self.velocity = OrderedDict()        # {objectID: (vx, vy)} — velocity estimate

        # Re-ID cache: store last centroid + embedding of recently deregistered IDs
        # {objectID: {'centroid': (cx, cy), 'embedding': tensor or None}}
        self.deregistered_cache = OrderedDict()
        self._CACHE_LIMIT = 20              # Keep at most 20 deregistered entries

        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance
        self.velocitySmoothing = velocitySmoothing

    def register(self, centroid, embedding=None):
        """Add a new object with a unique ID. ID counter always increments."""
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.velocity[self.nextObjectID] = (0.0, 0.0)  # Start at rest
        self.nextObjectID += 1

    def deregister(self, objectID):
        """Remove an object that has been missing too long. Cache its last position."""
        # Cache last centroid for potential re-ID
        self.deregistered_cache[objectID] = {
            'centroid': self.objects[objectID],
        }
        # Trim cache if too large (FIFO)
        while len(self.deregistered_cache) > self._CACHE_LIMIT:
            oldest = next(iter(self.deregistered_cache))
            del self.deregistered_cache[oldest]

        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.velocity[objectID]

    def rename_object(self, new_id, old_id):
        """Rename an active object ID to a historical ID (e.g. during Re-ID)."""
        if new_id in self.objects:
            self.objects[old_id] = self.objects.pop(new_id)
        if new_id in self.disappeared:
            self.disappeared[old_id] = self.disappeared.pop(new_id)
        if new_id in self.velocity:
            self.velocity[old_id] = self.velocity.pop(new_id)

    def predict(self):
        """
        Apply velocity to generate predicted centroid positions.
        Called before update() on frame-skipped frames so that tracker
        positions remain accurate even when YOLO didn't run.
        Returns predicted positions for all tracked objects.
        """
        predicted = OrderedDict()
        for objectID, (cx, cy) in self.objects.items():
            vx, vy = self.velocity[objectID]
            predicted[objectID] = (int(cx + vx), int(cy + vy))
        return predicted

    def update(self, inputRects, is_detection_frame=True):
        """
        Core tracking logic — called once per frame.

        Parameters
        ----------
        inputRects : list of (x1, y1, x2, y2)
            Bounding boxes from the detector for the current frame.
            Pass the real detections on detection frames; pass last_boxes
            (or []) on skipped frames — but set is_detection_frame=False.
        is_detection_frame : bool
            True  → YOLO ran this frame; disappeared counters updated normally.
            False → Skipped frame; disappeared counters NOT incremented.
                    Prevents 2x deregistration acceleration from frame-skipping.

        Returns
        -------
        OrderedDict of {objectID: (cx, cy)}
            Currently tracked objects and their centroid positions.
        """
        # ── Step 1: Compute centroids from bounding boxes ──────────────
        inputCentroids = []
        for (x1, y1, x2, y2) in inputRects:
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            inputCentroids.append((cX, cY))

        # ── CASE 1: No detections this frame ───────────────────────────
        # Only penalise disappeared counters on real detection frames.
        if len(inputCentroids) == 0:
            if is_detection_frame:
                # YOLO actually ran and found nothing — increment counters
                for objectID in list(self.disappeared.keys()):
                    self.disappeared[objectID] += 1
                    if self.disappeared[objectID] > self.maxDisappeared:
                        self.deregister(objectID)
            # On skipped frames: do nothing — centroids stay at predicted pos
            return self.objects

        # ── CASE 2: No existing objects tracked yet ────────────────────
        if len(self.objects) == 0:
            for centroid in inputCentroids:
                self.register(centroid)
            return self.objects

        # ── CASE 3: Match existing objects to new centroids ────────────
        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())

        # Use velocity-predicted positions for more accurate matching
        predictedCentroids = []
        for oid in objectIDs:
            cx, cy = self.objects[oid]
            vx, vy = self.velocity[oid]
            predictedCentroids.append((cx + vx, cy + vy))

        # Pairwise Euclidean distances: D[i][j] = dist(predicted_obj_i, new_centroid_j)
        D = dist.cdist(np.array(predictedCentroids), np.array(inputCentroids))

        # Hungarian (optimal) matching — guarantees globally optimal 1:1
        # assignment, preventing swap bugs that greedy matching can cause
        # when multiple faces appear simultaneously or are close together.
        row_ind, col_ind = linear_sum_assignment(D)

        usedRows = set()
        usedCols = set()

        for (row, col) in zip(row_ind, col_ind):
            if D[row, col] > self.maxDistance:
                continue

            # Match found: update centroid and velocity
            objectID = objectIDs[row]
            oldCx, oldCy = self.objects[objectID]
            newCx, newCy = inputCentroids[col]

            alpha = self.velocitySmoothing
            old_vx, old_vy = self.velocity[objectID]
            new_vx = alpha * (newCx - oldCx) + (1 - alpha) * old_vx
            new_vy = alpha * (newCy - oldCy) + (1 - alpha) * old_vy
            self.velocity[objectID] = (new_vx, new_vy)

            self.objects[objectID] = inputCentroids[col]
            self.disappeared[objectID] = 0
            usedRows.add(row)
            usedCols.add(col)

        # ── Handle unmatched existing objects ──────────────────────────
        unusedRows = set(range(0, D.shape[0])).difference(usedRows)
        unusedCols = set(range(0, D.shape[1])).difference(usedCols)

        if is_detection_frame:
            # Only penalise on real detection frames
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
        # On skipped frames, unmatched objects simply keep their current centroid

        # ── Handle unmatched new centroids → new people ────────────────
        for col in unusedCols:
            self.register(inputCentroids[col])

        return self.objects
