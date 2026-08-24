import os
import time
import cv2
import numpy as np

def init_directories(base_path):
    """
    Initializes the required project directories.
    """
    dirs = [
        os.path.join(base_path, "assets", "fallback"),
        os.path.join(base_path, "assets", "generated_portraits"),
        os.path.join(base_path, "screenshots"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"[INIT] Ensured directory exists: {d}")

class FPSCalculator:
    """
    Calculates and smooths the running frames-per-second (FPS).
    """
    def __init__(self, smoothing_factor=0.9):
        self.prev_time = time.time()
        self.fps = 30.0
        self.smoothing_factor = smoothing_factor

    def update(self):
        current_time = time.time()
        time_diff = current_time - self.prev_time
        self.prev_time = current_time
        
        if time_diff > 0:
            instant_fps = 1.0 / time_diff
            self.fps = (self.smoothing_factor * self.fps) + ((1.0 - self.smoothing_factor) * instant_fps)
        return int(self.fps)

def draw_styled_text(img, text, position, font_scale=0.55, color=(255, 255, 255), thickness=1, padding=8):
    """
    Draws text with a beautiful glassmorphism semi-transparent background card.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position

    # Background card coordinates
    x1 = x - padding
    y1 = y - text_h - padding
    x2 = x + text_w + padding
    y2 = y + baseline + padding

    # Create overlay for semi-transparent background
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 25, 200), -1) # Dark card
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 180, 200, 100), 1) # Thin border

    # Blend overlay with original image
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)

    # Draw text
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

def draw_glass_panel(img, top_left, bottom_right, bg_color=(20, 20, 25), border_color=(180, 180, 200), alpha=0.45):
    """
    Draws a semi-transparent panel/card on the screen for the GUI.
    """
    overlay = img.copy()
    cv2.rectangle(overlay, top_left, bottom_right, bg_color, -1)
    cv2.rectangle(overlay, top_left, bottom_right, border_color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
