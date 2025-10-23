"""
counter.py
Count people entering or exiting based on tracked centroids and a virtual line.
"""

from collections import defaultdict, deque
import cv2

class FootfallCounter:
    def __init__(self, line_position=300):
        """
        Initialize counter.

        Args:
            line_position (int): y-coordinate of horizontal counting line
        """
        self.line_y = line_position
        self.counts_in = 0
        self.counts_out = 0
        self.track_history = defaultdict(lambda: deque(maxlen=32))  # store centroids
        self.counted_ids = {}  # object_id -> 'in'/'out'

    def update_counts(self, objects):
        """
        Update counts based on tracked objects.

        Args:
            objects (dict): objectID -> (centroid, bbox)
        """
        for object_id, (centroid, bbox) in objects.items():
            cx, cy = centroid
            # save history
            self.track_history[object_id].append((cx, cy))

            hist = self.track_history[object_id]

            # Check for crossing if object not counted yet
            if len(hist) >= 2 and object_id not in self.counted_ids:
                prev_y = hist[-2][1]
                cur_y = hist[-1][1]

                # Crossing down (above -> below)
                if prev_y < self.line_y and cur_y >= self.line_y:
                    self.counts_in += 1
                    self.counted_ids[object_id] = 'in'

                # Crossing up (below -> above)
                elif prev_y > self.line_y and cur_y <= self.line_y:
                    self.counts_out += 1
                    self.counted_ids[object_id] = 'out'

    def draw_info(self, frame, objects):
        """
        Draw counts, line, and trajectories on frame.

        Args:
            frame (np.array): BGR image
            objects (dict): objectID -> (centroid, bbox)

        Returns:
            frame (np.array): annotated image
        """
        H, W = frame.shape[:2]

        # Draw horizontal counting line
        cv2.line(frame, (0, self.line_y), (W, self.line_y), (0, 0, 255), 2)

        # Draw tracked objects
        for object_id, (centroid, bbox) in objects.items():
            cx, cy = centroid
            x1, y1, x2, y2 = bbox

            # Draw bbox and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"ID {object_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Draw centroid
            cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

            # Draw trajectory
            hist = self.track_history[object_id]
            for i in range(1, len(hist)):
                pt1 = hist[i-1]
                pt2 = hist[i]
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

        # Draw counts
        text = f"In: {self.counts_in}  Out: {self.counts_out}"
        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return frame
