import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os

class HandTracker:
    """
    Tracks hand landmarks using MediaPipe Tasks API.
    Includes a simulated hand landmark generator for testing in mock mode.
    """
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8), # Index
        (5, 9), (9, 10), (10, 11), (11, 12), # Middle
        (9, 13), (13, 14), (14, 15), (15, 16), # Ring
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
    ]

    def __init__(self, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7):
        base_path = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_path, 'hand_landmarker.task')
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence)
        
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.mock_t = 0.0

    def process_frame(self, frame, mock=False):
        """
        Processes a frame and returns a list of hands, where each hand is a dictionary
        containing landmarks in pixel coordinates.
        """
        h, w, c = frame.shape
        
        if mock:
            return self._generate_mock_landmarks(w, h)

        # MediaPipe requires RGB images
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        detection_result = self.detector.detect(mp_image)
        
        detected_hands = []
        if detection_result.hand_landmarks:
            for hand_lms in detection_result.hand_landmarks:
                landmarks = []
                for lm in hand_lms:
                    # Convert to pixel coordinates
                    px, py = int(lm.x * w), int(lm.y * h)
                    landmarks.append((px, py))
                detected_hands.append({
                    'landmarks': landmarks,
                    'raw': hand_lms
                })
        return detected_hands

    def draw_landmarks(self, frame, hands):
        """
        Draws custom stylized landmarks and bone connections (golden-cyan HUD).
        """
        for hand in hands:
            landmarks = hand['landmarks']
            
            # 1. Draw connections (bones) with a glowing gold/orange line
            for connection in self.HAND_CONNECTIONS:
                start_idx = connection[0]
                end_idx = connection[1]
                
                # Check boundaries to be safe
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    p1 = landmarks[start_idx]
                    p2 = landmarks[end_idx]
                    cv2.line(frame, p1, p2, (0, 180, 255), 2, cv2.LINE_AA) # Glowing orange/gold line

            # 2. Draw joints with cyan circles
            for idx, pt in enumerate(landmarks):
                # Color code specific landmarks
                if idx in [4, 8, 12]: # Thumb, Index, Middle tips
                    cv2.circle(frame, pt, 7, (255, 230, 0), -1, cv2.LINE_AA) # Glowing cyan tip
                    cv2.circle(frame, pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, pt, 4, (255, 255, 0), -1, cv2.LINE_AA) # Cyan joint

    def _generate_mock_landmarks(self, width, height):
        """
        Generates a simulated 21-landmark hand structure that animates
        to simulate pinch, expand, and movement gestures.
        """
        self.mock_t += 0.04
        
        # Hand moves in a figure-8 (Lissajous) orbit
        base_x = int(width * 0.7 + math.sin(self.mock_t * 0.6) * 120)
        base_y = int(height * 0.6 + math.sin(self.mock_t * 1.2) * 60)
        
        # Distance oscillation (simulating pinch/expand)
        # Periodically close fingers together, then spread them wide
        pinch_factor = 0.5 + 0.5 * math.sin(self.mock_t * 0.8) # 0.0 (pinch) to 1.0 (expand)
        
        landmarks = [None] * 21
        
        # Wrist (0)
        landmarks[0] = (base_x, base_y)
        
        # Thumb: 1, 2, 3, 4
        landmarks[1] = (base_x - 30, base_y - 20)
        landmarks[2] = (base_x - 60, base_y - 40)
        landmarks[3] = (base_x - 80 - int(20 * pinch_factor), base_y - 60)
        landmarks[4] = (base_x - 90 - int(45 * pinch_factor), base_y - 80) # Thumb Tip
        
        # Index: 5, 6, 7, 8
        landmarks[5] = (base_x - 20, base_y - 60)
        landmarks[6] = (base_x - 25, base_y - 90)
        landmarks[7] = (base_x - 20 - int(10 * pinch_factor), base_y - 120)
        landmarks[8] = (base_x - 15 - int(25 * pinch_factor), base_y - 145) # Index Tip
        
        # Middle: 9, 10, 11, 12
        landmarks[9] = (base_x + 10, base_y - 65)
        landmarks[10] = (base_x + 15, base_y - 100)
        landmarks[11] = (base_x + 20, base_y - 130)
        landmarks[12] = (base_x + 25, base_y - 155) # Middle Tip
        
        # Ring: 13, 14, 15, 16
        landmarks[13] = (base_x + 35, base_y - 60)
        landmarks[14] = (base_x + 45, base_y - 90)
        landmarks[15] = (base_x + 50, base_y - 115)
        landmarks[16] = (base_x + 55, base_y - 135) # Ring Tip
        
        # Pinky: 17, 18, 19, 20
        landmarks[17] = (base_x + 55, base_y - 50)
        landmarks[18] = (base_x + 70, base_y - 75)
        landmarks[19] = (base_x + 78, base_y - 95)
        landmarks[20] = (base_x + 85, base_y - 110) # Pinky Tip
        
        return [{'landmarks': landmarks, 'raw': None}]
