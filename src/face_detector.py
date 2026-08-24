import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os

class FaceDetector:
    """
    Detects faces in real time using MediaPipe Face Detection Tasks API.
    Includes a synchronized mock face box tracker for testing in mock mode.
    """
    def __init__(self, min_detection_confidence=0.5):
        base_path = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_path, 'blaze_face_short_range.tflite')
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_detection_confidence
        )
        self.detector = vision.FaceDetector.create_from_options(options)
        self.mock_t = 0.0

    def detect_face(self, frame, mock=False):
        """
        Detects faces and returns the bounding box (x, y, w, h) of the largest face.
        """
        h, w, c = frame.shape
        
        if mock:
            self.mock_t += 0.05
            # Syncs perfectly with Camera's mock head movement math
            head_x = int(w / 2 + math.sin(self.mock_t) * 20)
            head_y = int(h / 2 - 20 + math.cos(self.mock_t * 0.8) * 10)
            
            # Oval size is (85, 110)
            xmin = max(0, head_x - 85)
            ymin = max(0, head_y - 110)
            box_w = 170
            box_h = 220
            return (xmin, ymin, box_w, box_h)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)
        
        if not results.detections:
            return None
            
        largest_face = None
        max_area = 0
        
        for detection in results.detections:
            bbox = detection.bounding_box
            # The bounding box from tasks API is already in pixel coordinates
            xmin = int(bbox.origin_x)
            ymin = int(bbox.origin_y)
            box_w = int(bbox.width)
            box_h = int(bbox.height)
            
            # Bounds protection
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            box_w = min(box_w, w - xmin)
            box_h = min(box_h, h - ymin)
            
            area = box_w * box_h
            if area > max_area:
                max_area = area
                largest_face = (xmin, ymin, box_w, box_h)
                
        return largest_face

    def draw_face_box(self, frame, bbox):
        """
        Draws a HUD-style face border with retro-futuristic bracket corners.
        """
        if bbox is None:
            return
            
        x, y, w, h = bbox
        color = (255, 230, 0) # Magical cyan
        thickness = 1
        
        # Draw a thin rectangle overlay
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
        
        # Bracket length and thickness
        length = 15
        corner_thickness = 3
        
        # Top-left corner
        cv2.line(frame, (x, y), (x + length, y), color, corner_thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + length), color, corner_thickness, cv2.LINE_AA)
        # Top-right corner
        cv2.line(frame, (x + w, y), (x + w - length, y), color, corner_thickness, cv2.LINE_AA)
        cv2.line(frame, (x + w, y), (x + w, y + length), color, corner_thickness, cv2.LINE_AA)
        # Bottom-left corner
        cv2.line(frame, (x, y + h), (x + length, y + h), color, corner_thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y + h), (x, y + h - length), color, corner_thickness, cv2.LINE_AA)
        # Bottom-right corner
        cv2.line(frame, (x + w, y + h), (x + w - length, y + h), color, corner_thickness, cv2.LINE_AA)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - length), color, corner_thickness, cv2.LINE_AA)
