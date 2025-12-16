# drowsiness_core_mediapipe.py
import mediapipe as mp
import numpy as np
from collections import deque
from math import hypot

mp_face_mesh = mp.solutions.face_mesh

# Left and right eye landmark indices from Mediapipe FaceMesh
# We'll use a small set for EAR-like measure (approximate)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]   # approximate
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380] # approximate

class MediapipeFace:
    def __init__(self, refine=False, max_num_faces=1, min_detection_confidence=0.5):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5)

    def find_face_landmarks(self, image):
        # image: BGR
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        # return list of landmarks (x,y) in pixel coords for first face
        h, w, _ = image.shape
        landmarks = results.multi_face_landmarks[0].landmark
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        return pts

def eye_aspect_ratio_from_points(eye_pts):
    # eye_pts: list of 6 (x,y) points in same order as LEFT_EYE_IDX
    # EAR formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    def dist(a,b):
        return hypot(a[0]-b[0], a[1]-b[1])
    A = dist(eye_pts[1], eye_pts[5])
    B = dist(eye_pts[2], eye_pts[4])
    C = dist(eye_pts[0], eye_pts[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def get_eye_ear(pts):
    # pts: list of all face mesh points (pixel coords)
    try:
        left = [pts[i] for i in LEFT_EYE_IDX]
        right = [pts[i] for i in RIGHT_EYE_IDX]
    except Exception:
        return None, None
    left_ear = eye_aspect_ratio_from_points(left)
    right_ear = eye_aspect_ratio_from_points(right)
    return left_ear, right_ear
