import numpy as np
import math


class FeatureExtractor:
    def compute_angle(self, a, b, c):
        """Compute the angle (in radians) at point b given three points a-b-c."""
        ba = np.array(a) - np.array(b)
        bc = np.array(c) - np.array(b)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
        return math.degrees(math.acos(cos_angle))


    def compute_distance(self, a, b):
        """Euclidean distance between two points."""
        return np.linalg.norm(np.array(a) - np.array(b))


    def vectorise(self, bbox, keypoints):
        """Convert a single YOLO pose result (bbox + keypoints) into feature vector."""
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        if bw == 0 or bh == 0:
            return None

        # --- Normalize keypoints ---
        coords = []
        for (x, y) in keypoints.xy[0]:
            x_rel = (x - cx) / (bw / 2)
            y_rel = (y - cy) / (bh / 2)
            coords.append((x_rel, y_rel))
        flattened = [v for xy in coords for v in xy]

        # --- Distances (12 pairs) ---
        dist_pairs = [
            (5, 7), (7, 9), (6, 8), (8, 10),
            (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 6), (11, 12), (5, 11), (6, 12)
        ]
        distances = [self.compute_distance(coords[a], coords[b]) for a, b in dist_pairs]

        # --- Angles (6 triplets) ---
        angle_triplets = [
            (5, 7, 9), (6, 8, 10),
            (11, 13, 15), (12, 14, 16),
            (5, 11, 13), (6, 12, 14)
        ]
        angles = [self.compute_angle(coords[a], coords[b], coords[c]) for a, b, c in angle_triplets]

        # --- Combine ---
        features = flattened + distances + angles
        return np.array(features, dtype=np.float32)

        