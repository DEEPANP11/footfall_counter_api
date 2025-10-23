"""
tracker.py
Centroid-based tracker to track people across frames.
"""

from collections import OrderedDict, deque
import numpy as np

class CentroidTracker:
    def __init__(self, max_disappeared=40, max_distance=50):
        """
        Initialize the tracker.

        Args:
            max_disappeared (int): Frames to wait before deregistering lost object
            max_distance (int): Max distance between centroids to consider same object
        """
        self.next_object_id = 0
        self.objects = OrderedDict()      # objectID -> (centroid, bbox)
        self.disappeared = OrderedDict()  # objectID -> number of disappeared frames
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        """Register a new object with a unique ID."""
        self.objects[self.next_object_id] = (centroid, bbox)
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        """Remove an object from tracking."""
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]

    def update(self, rects):
        """
        Update tracker with new bounding boxes.

        Args:
            rects (list): List of [x1, y1, x2, y2]

        Returns:
            objects (OrderedDict): objectID -> (centroid, bbox)
        """
        if len(rects) == 0:
            # Increment disappeared counter for all objects
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        # Compute centroids for new rects
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids[i] = (cX, cY)

        # If no existing objects, register all
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(tuple(input_centroids[i]), rects[i])
        else:
            # Grab object IDs and centroids
            object_ids = list(self.objects.keys())
            object_centroids = [self.objects[oid][0] for oid in object_ids]

            # Compute distance matrix between existing objects and new centroids
            D = np.linalg.norm(np.array(object_centroids)[:, None] - input_centroids[None, :], axis=2)

            # Match objects to centroids based on smallest distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (r, c) in zip(rows, cols):
                if r in used_rows or c in used_cols:
                    continue
                if D[r, c] > self.max_distance:
                    continue

                object_id = object_ids[r]
                self.objects[object_id] = (tuple(input_centroids[c]), rects[c])
                self.disappeared[object_id] = 0

                used_rows.add(r)
                used_cols.add(c)

            # Handle disappeared objects
            unused_rows = set(range(D.shape[0])).difference(used_rows)
            for r in unused_rows:
                object_id = object_ids[r]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # Register new objects
            unused_cols = set(range(D.shape[1])).difference(used_cols)
            for c in unused_cols:
                self.register(tuple(input_centroids[c]), rects[c])

        return self.objects
