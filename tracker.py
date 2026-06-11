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

ID assignment principle:
  - nextObjectID is a global counter that only increments, NEVER resets or reuses
  - Even if a person leaves and returns, they get a new ID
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


class CentroidTracker:
    def __init__(self, maxDisappeared=50, maxDistance=80, velocitySmoothing=0.4):
        """
        Parameters
        ----------
        maxDisappeared : int
            Number of consecutive frames an object can be missing before it is
            deregistered. Default 50 ≈ ~1.5 seconds at 30 FPS. This handles
            brief occlusions (e.g., person turns head momentarily).
        maxDistance : int
            Maximum pixel distance to consider a centroid match valid.
            If the closest centroid is farther than this, we treat it as a
            different person rather than a moved one. Increased to 80 pixels
            to handle frame-skip scenarios (person may move further between
            processed frames).
        velocitySmoothing : float
            Exponential moving average factor for velocity. 0 = no velocity
            tracking (pure centroid), 1 = always use last displacement.
            0.4 gives smooth but responsive velocity estimation.
        """
        self.nextObjectID = 0                # Global counter — never decremented
        self.objects = OrderedDict()         # {objectID: (cx, cy)} — active tracks
        self.disappeared = OrderedDict()     # {objectID: int} — frames since last seen
        self.velocity = OrderedDict()        # {objectID: (vx, vy)} — velocity estimate
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance
        self.velocitySmoothing = velocitySmoothing

    def register(self, centroid):
        """Add a new object with a unique ID. ID counter always increments."""
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.velocity[self.nextObjectID] = (0.0, 0.0)  # Start at rest
        self.nextObjectID += 1

    def deregister(self, objectID):
        """Remove an object that has been missing too long."""
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.velocity[objectID]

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

    def update(self, inputRects):
        """
        Core tracking logic — called once per frame.

        Parameters
        ----------
        inputRects : list of (x1, y1, x2, y2)
            Bounding boxes from the detector for the current frame.

        Returns
        -------
        OrderedDict of {objectID: (cx, cy)}
            Currently tracked objects and their centroid positions.
        """
        # ── Step 1: Compute centroids from bounding boxes ──────────────
        # centroid_x = (x1 + x2) / 2,  centroid_y = (y1 + y2) / 2
        inputCentroids = []
        for (x1, y1, x2, y2) in inputRects:
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            inputCentroids.append((cX, cY))

        # ── CASE 1: No detections this frame ───────────────────────────
        # Every tracked object's disappeared counter goes up.
        # If any exceed the threshold, they've left the scene — deregister.
        if len(inputCentroids) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # ── CASE 2: No existing objects tracked yet ────────────────────
        # First frame with detections: register every centroid as a new person.
        if len(self.objects) == 0:
            for centroid in inputCentroids:
                self.register(centroid)
            return self.objects

        # ── CASE 3: Match existing objects to new centroids ────────────
        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())

        # Use velocity-predicted positions for more accurate matching
        # on subsequent frames (helps with fast-moving faces)
        predictedCentroids = []
        for oid in objectIDs:
            cx, cy = self.objects[oid]
            vx, vy = self.velocity[oid]
            predictedCentroids.append((cx + vx, cy + vy))

        # scipy.spatial.distance.cdist computes the pairwise Euclidean distance
        # between every predicted centroid (rows) and every new centroid (columns).
        # Result: D[i][j] = distance from predicted object i to new centroid j.
        D = dist.cdist(np.array(predictedCentroids), np.array(inputCentroids))

        # Greedy matching: sort rows by their smallest distance, then pick
        # the column (new centroid) that each row is closest to.
        rows = D.min(axis=1).argsort()       # Existing objects sorted by best match
        cols = D.argmin(axis=1)[rows]         # Corresponding best new centroid index

        usedRows = set()  # Existing objects already matched
        usedCols = set()  # New centroids already claimed

        for (row, col) in zip(rows, cols):
            # Skip if either side already matched (prevent double assignment)
            if row in usedRows or col in usedCols:
                continue
            # Skip if distance exceeds max — these are not the same person
            if D[row, col] > self.maxDistance:
                continue

            # Match found: update this object's centroid to the new position
            objectID = objectIDs[row]
            oldCx, oldCy = self.objects[objectID]
            newCx, newCy = inputCentroids[col]

            # Update velocity using exponential moving average
            # new_v = alpha * displacement + (1 - alpha) * old_v
            alpha = self.velocitySmoothing
            old_vx, old_vy = self.velocity[objectID]
            new_vx = alpha * (newCx - oldCx) + (1 - alpha) * old_vx
            new_vy = alpha * (newCy - oldCy) + (1 - alpha) * old_vy
            self.velocity[objectID] = (new_vx, new_vy)

            self.objects[objectID] = inputCentroids[col]
            self.disappeared[objectID] = 0  # Reset disappeared counter
            usedRows.add(row)
            usedCols.add(col)

        # ── Handle unmatched existing objects (in ALL cases) ───────────
        # These tracked objects had no matching new centroid this frame.
        # Increment their disappeared counter; deregister if over threshold.
        unusedRows = set(range(0, D.shape[0])).difference(usedRows)
        unusedCols = set(range(0, D.shape[1])).difference(usedCols)

        for row in unusedRows:
            objectID = objectIDs[row]
            self.disappeared[objectID] += 1
            if self.disappeared[objectID] > self.maxDisappeared:
                self.deregister(objectID)

        # ── Handle unmatched new centroids ─────────────────────────────
        # These are faces that don't match any existing object → new people.
        for col in unusedCols:
            self.register(inputCentroids[col])

        return self.objects
