import os
import threading
import time
import math
import cv2
import numpy as np

class Camera:
    """
    Handles webcam capture using a dedicated background thread to keep FPS high.
    Includes a synthetic mock mode if no physical camera is connected.
    """
    def __init__(self, camera_index=0, width=1280, height=720, mock=False):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mock = mock
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None
        
        # Mock mode animation variables
        self.mock_t = 0.0
        self.mock_bg = None
        
        if self.mock:
            # Resolve absolute path to assets/mock_background.png
            base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            bg_path = os.path.join(base_path, "assets", "mock_background.png")
            if os.path.exists(bg_path):
                img = cv2.imread(bg_path)
                if img is not None:
                    self.mock_bg = cv2.resize(img, (self.width, self.height))
                    print(f"[CAMERA] Loaded mock background image from: {bg_path}")

    def start(self):
        self.running = True
        
        if self.mock:
            print("[CAMERA] Initializing in MOCK mode...")
            self.frame = self._generate_mock_frame()
            self.thread = threading.Thread(target=self._mock_update, daemon=True)
            self.thread.start()
            return True
            
        # Try to open physical camera
        # DSHOW is faster on Windows, falls back to default if unavailable
        backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.camera_index, backend)
        
        if not self.cap.isOpened():
            # Fallback to default backend if DSHOW fails
            if os.name == 'nt':
                self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_ANY)
                
        if not self.cap.isOpened():
            print("[CAMERA] Warning: Unable to open physical camera. Falling back to MOCK mode.")
            self.mock = True
            self.frame = self._generate_mock_frame()
            self.thread = threading.Thread(target=self._mock_update, daemon=True)
            self.thread.start()
            return True
            
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        # Read actual dimensions (might differ depending on camera support)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAMERA] Physical camera started successfully. Resolution: {self.width}x{self.height}")
        
        # Read the first frame
        ret, frame = self.cap.read()
        if ret:
            self.frame = cv2.flip(frame, 1) # Flip horizontally (mirror)
        else:
            self.frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            
        # Start capture thread
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return True

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Flip horizontally to match mirror expectation
                flipped = cv2.flip(frame, 1)
                with self.lock:
                    self.frame = flipped
            else:
                time.sleep(0.01)

    def _mock_update(self):
        while self.running:
            frame = self._generate_mock_frame()
            with self.lock:
                self.frame = frame
            time.sleep(0.03) # Caps mock feed around 30 FPS

    def _generate_mock_frame(self):
        self.mock_t += 0.04
        
        # Scenario A: We have a realistic webcam background image loaded
        if self.mock_bg is not None:
            # 1. Subtle camera sway (affine translation)
            dx = math.sin(self.mock_t * 0.7) * 3.0
            dy = math.cos(self.mock_t * 0.5) * 2.0
            
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            frame = cv2.warpAffine(self.mock_bg, M, (self.width, self.height))
            
            # 2. Add realistic digital sensor grain noise
            noise = np.random.normal(0, 1.5, frame.shape).astype(np.int8)
            frame = cv2.add(frame, noise, dtype=cv2.CV_8U)
            
            # 3. Add very subtle camera scanning scanlines overlay
            scanlines = frame.copy()
            for y in range(0, self.height, 4):
                cv2.line(scanlines, (0, y), (self.width, y), (10, 10, 10), 1)
            cv2.addWeighted(scanlines, 0.04, frame, 0.96, 0, frame)
            
            return frame

        # Scenario B: Fallback to geometric drawing if file is missing
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # 1. Warm cozy background wall
        cv2.rectangle(frame, (0, 0), (self.width, self.height), (45, 55, 65), -1)
        
        # 2. Draw a window with a green sky background
        cv2.rectangle(frame, (80, 60), (380, 360), (80, 100, 120), -1)
        cv2.rectangle(frame, (90, 70), (370, 350), (220, 200, 140), -1)
        
        cv2.line(frame, (230, 70), (230, 350), (80, 100, 120), 4)
        cv2.line(frame, (90, 210), (370, 210), (80, 100, 120), 4)
        
        cv2.rectangle(frame, (200, 330), (260, 350), (50, 70, 90), -1)
        cv2.ellipse(frame, (215, 320), (15, 10), 0, 0, 360, (60, 120, 80), -1)
        cv2.ellipse(frame, (245, 320), (15, 10), 0, 0, 360, (70, 130, 90), -1)
        
        # 3. Draw torso and head
        head_x = int(self.width / 2 + math.sin(self.mock_t) * 20)
        head_y = int(self.height / 2 - 20 + math.cos(self.mock_t * 0.8) * 10)
        
        cv2.ellipse(frame, (head_x, head_y + 240), (160, 100), 0, 0, 360, (90, 75, 60), -1)
        cv2.ellipse(frame, (head_x, head_y + 140), (35, 45), 0, 0, 360, (180, 200, 235), -1)
        cv2.ellipse(frame, (head_x, head_y), (85, 110), 0, 0, 360, (180, 200, 235), -1)
        
        cv2.ellipse(frame, (head_x, head_y - 65), (95, 75), 0, 0, 360, (40, 50, 60), -1)
        cv2.ellipse(frame, (head_x - 50, head_y - 30), (30, 45), 0, 0, 360, (40, 50, 60), -1)
        cv2.ellipse(frame, (head_x + 50, head_y - 30), (30, 45), 0, 0, 360, (40, 50, 60), -1)
        
        cv2.circle(frame, (head_x - 30, head_y - 15), 8, (60, 50, 45), -1)
        cv2.circle(frame, (head_x + 30, head_y - 15), 8, (60, 50, 45), -1)
        cv2.circle(frame, (head_x - 28, head_y - 17), 3, (255, 255, 255), -1)
        cv2.circle(frame, (head_x + 32, head_y - 17), 3, (255, 255, 255), -1)
        
        cv2.line(frame, (head_x - 45, head_y - 32), (head_x - 15, head_y - 28), (40, 50, 60), 3)
        cv2.line(frame, (head_x + 15, head_y - 28), (head_x + 45, head_y - 32), (40, 50, 60), 3)
        
        cv2.line(frame, (head_x, head_y - 5), (head_x, head_y + 10), (140, 160, 195), 2)
        cv2.line(frame, (head_x, head_y + 10), (head_x + 5, head_y + 10), (140, 160, 195), 2)
        
        blush_overlay = frame.copy()
        cv2.circle(blush_overlay, (head_x - 45, head_y + 15), 15, (160, 160, 240), -1)
        cv2.circle(blush_overlay, (head_x + 45, head_y + 15), 15, (160, 160, 240), -1)
        cv2.addWeighted(blush_overlay, 0.25, frame, 0.75, 0, frame)
        
        cv2.ellipse(frame, (head_x, head_y + 35), (22, 12), 0, 0, 180, (60, 50, 45), 3, cv2.LINE_AA)
        
        scanlines = frame.copy()
        for y in range(0, self.height, 4):
            cv2.line(scanlines, (0, y), (self.width, y), (20, 20, 20), 1)
        cv2.addWeighted(scanlines, 0.08, frame, 0.92, 0, frame)
        
        return frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
        print("[CAMERA] Stopped camera feed.")
