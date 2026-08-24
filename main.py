import os
import sys

# Auto-re-execute using the virtual environment interpreter if running globally
if not (sys.base_prefix != sys.prefix):
    base_path = os.path.dirname(os.path.abspath(__file__))
    venv_python = os.path.join(base_path, ".venv", "Scripts", "python.exe")
    if os.path.exists(venv_python):
        import subprocess
        # Transparently re-run inside virtual environment
        sys.exit(subprocess.call([venv_python] + sys.argv))
    else:
        print("\n" + "!"*70)
        print("ERROR: Virtual environment not found!")
        print("Please set up the Python 3.12 virtual environment first:")
        print("  py -3.12 -m venv .venv")
        print("  .venv\\Scripts\\pip install -r requirements.txt")
        print("!"*70 + "\n")
        sys.exit(1)

import time
import math
import argparse
import cv2
import numpy as np

# Adjust path to import from src
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from camera import Camera
from hand_tracker import HandTracker
from face_detector import FaceDetector
from gesture_detector import GestureDetector
from portrait_generator import PortraitGenerator
from image_overlay import overlay_transparent_image
from effects import EffectsManager
import utils

def main():
    parser = argparse.ArgumentParser(description="Gesture Ghibli Mirror - Interactive AI Webcam Application")
    parser.add_argument("--camera-idx", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--mock", action="store_true", help="Run with simulated camera feed and gestures for testing")
    args = parser.parse_args()

    # Get absolute paths
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Initialize folders
    utils.init_directories(base_path)

    # 2. Initialize application state
    camera = Camera(camera_index=args.camera_idx, width=1280, height=720, mock=args.mock)
    hand_tracker = HandTracker(max_num_hands=1) # Focus tracking on one primary hand
    face_detector = FaceDetector()
    gesture_detector = GestureDetector()
    portrait_generator = PortraitGenerator(base_path)
    effects_manager = EffectsManager()
    fps_calc = utils.FPSCalculator()

    # Control and session variables
    show_landmarks = True
    interaction_paused = False
    screenshot_toast_time = 0.0
    
    # Mirror awake & auto-capture states
    person_opacity = 0.0
    face_lost_time = None
    custom_portrait_generated = False
    
    # Initialize camera
    if not camera.start():
        print("[CRITICAL] Failed to start camera. Exiting.")
        return

    window_name = "Gesture Ghibli Mirror"
    cv2.namedWindow(window_name)

    print("\n" + "="*50)
    print("GESTURE GHIBLI MIRROR STARTED")
    print("="*50)
    print("Controls:")
    print("  G / R -> Capture face & Generate / Regenerate Ghibli Portrait")
    print("  S     -> Save screenshot of mirror")
    print("  H     -> Toggle hand skeleton drawing")
    print("  P     -> Pause / Resume Ghibli portrait rendering")
    print("  ESC   -> Quit application safely")
    print("="*50 + "\n")

    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                # Small wait and try again
                time.sleep(0.01)
                continue

            frame_h, frame_w = frame.shape[:2]
            
            # 3. Process Face Detection & Track person presence
            face_bbox = face_detector.detect_face(frame, mock=args.mock)

            # Track person presence & manage mirror awake state (fade to black if absent)
            if face_bbox is not None:
                face_lost_time = None
                # Smoothly reveal person (webcam feed)
                person_opacity = min(1.0, person_opacity + 0.05)
            else:
                if face_lost_time is None:
                    face_lost_time = time.time()
                
                # Smoothly fade to black
                person_opacity = max(0.0, person_opacity - 0.05)
                
                # If face is lost for more than 2.5 seconds, reset session & clear generated portrait
                if time.time() - face_lost_time > 2.5:
                    if custom_portrait_generated:
                        print("[SESSION] User left the screen. Resetting mirror and clearing cached portrait.")
                        portrait_generator.reset_portrait()
                        custom_portrait_generated = False

            # 4. Fetch the active portrait and generator status
            active_portrait = portrait_generator.get_portrait()
            is_generating = portrait_generator.is_generating
            status_text = portrait_generator.status_message

            # 5. Process Hand Landmarks & Gestures (only if user is visible/detected)
            hands = hand_tracker.process_frame(frame, mock=args.mock)
            
            # Default state properties
            gesture_active = False
            midpoint = None
            size = 0

            # Only track hand gestures if person is visible on screen
            if hands and person_opacity >= 0.8 and not interaction_paused:
                primary_hand = hands[0]
                gesture_active, midpoint, size = gesture_detector.process(primary_hand, frame_w, frame_h)
            else:
                gesture_detector.reset()

            # Auto-Capture & Generate:
            # If gesture becomes active, and we have not generated a custom Ghibli character yet,
            # capture the face crop and auto-trigger background generation!
            if gesture_active and not custom_portrait_generated and not is_generating and face_bbox is not None:
                fx, fy, fw, fh = face_bbox
                pad_w = int(fw * 0.3)
                pad_h = int(fh * 0.4)
                
                crop_x1 = max(0, fx - pad_w)
                crop_y1 = max(0, fy - pad_h)
                crop_x2 = min(frame_w, fx + fw + pad_w)
                crop_y2 = min(frame_h, fy + fh + pad_h)
                
                face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if face_crop.size > 0:
                    print("[SESSION] Hand gesture active! Auto-capturing face and generating Ghibli portrait...")
                    portrait_generator.trigger_generation(face_crop)
                    custom_portrait_generated = True

            # 6. Apply Visual Effects & Transparent Overlay
            # Update transitions, pulsing clocks, and particle engines
            effects_manager.update(gesture_active, midpoint, size)

            # Draw radial soft glow behind the portrait
            if midpoint is not None:
                effects_manager.draw_glow(frame, midpoint, size)

            # Draw transparent portrait vignette (or magical loading spinner if generating)
            show_overlay = active_portrait is not None and custom_portrait_generated and not is_generating
            
            if show_overlay and midpoint is not None:
                frame = overlay_transparent_image(
                    background=frame,
                    overlay=active_portrait,
                    center_x=midpoint[0],
                    center_y=midpoint[1],
                    size=size,
                    opacity=effects_manager.opacity
                )
            elif is_generating and midpoint is not None and effects_manager.opacity > 0:
                # Draw a rotating magical loading vortex between fingers
                angle = int(time.time() * 240) % 360
                cv2.ellipse(frame, midpoint, (size // 3, size // 3), angle, 0, 300, (120, 220, 255), 2, cv2.LINE_AA)
                cv2.ellipse(frame, midpoint, (size // 4, size // 4), -angle, 0, 270, (255, 235, 180), 2, cv2.LINE_AA)
                cv2.circle(frame, midpoint, 4, (255, 255, 255), -1, cv2.LINE_AA)

            # Draw magical animated pulsing border
            if midpoint is not None:
                effects_manager.draw_border(frame, midpoint, size)

            # Draw floating sparkles/particles
            effects_manager.draw_particles(frame)

            # Draw face brackets box if no hand is currently showing the portrait
            # This keeps the UI cleaner and doesn't clutter the screen during active gestures
            if face_bbox is not None and not gesture_active:
                face_detector.draw_face_box(frame, face_bbox)

            # Draw hand skeleton landmarks if enabled
            if show_landmarks and hands:
                hand_tracker.draw_landmarks(frame, hands)

            # 7. Render glassmorphism HUD Panel and instructions
            # Main header card
            utils.draw_glass_panel(frame, (10, 10), (380, 75), bg_color=(25, 20, 20), border_color=(255, 200, 0), alpha=0.5)
            cv2.putText(frame, "GESTURE GHIBLI MIRROR", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            # FPS and Status indicators
            fps = fps_calc.update()
            status_color = (0, 255, 0) if status_text in ["READY", "SUCCESS"] else (0, 165, 255) if status_text == "GENERATING..." else (0, 0, 255)
            cv2.putText(frame, f"FPS: {fps}  |  STATUS: ", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, status_text, (155, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)

            # Keybindings instruction panel
            utils.draw_glass_panel(frame, (10, frame_h - 175), (280, frame_h - 10), bg_color=(20, 20, 25), border_color=(150, 150, 150), alpha=0.55)
            cv2.putText(frame, "CONTROLS HUD", (20, frame_h - 155), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, "-----------------------", (20, frame_h - 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1, cv2.LINE_AA)
            cv2.putText(frame, "G / R : Generate Portrait", (20, frame_h - 128), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, "S     : Save Screenshot", (20, frame_h - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, "H     : Toggle Landmarks", (20, frame_h - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, "P     : Pause Interaction", (20, frame_h - 74), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, "ESC   : Exit App", (20, frame_h - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)

            # Dynamic prompt banner
            if status_text == "GENERATING...":
                utils.draw_styled_text(frame, "AI MAGIC PAINTING IN PROGRESS...", (int(frame_w/2 - 160), int(frame_h - 40)), font_scale=0.6, color=(0, 180, 255), padding=12)
            elif not gesture_active and active_portrait is not None:
                utils.draw_styled_text(frame, "SPREAD THUMB AND INDEX FINGER TO SUMMON PORTRAIT", (int(frame_w/2 - 250), int(frame_h - 40)), font_scale=0.5, color=(255, 255, 255), padding=10)

            # Render "Screenshot Saved!" toast notification
            if time.time() - screenshot_toast_time < 1.5:
                utils.draw_styled_text(frame, "SCREENSHOT SAVED!", (frame_w - 240, 50), font_scale=0.55, color=(0, 255, 0), padding=12)

            # 8. Awake-State Mirror Blending (Fade to Black / Awake message when person absent)
            if person_opacity < 1.0:
                dark_bg = np.zeros_like(frame)
                pulse = 0.5 + 0.45 * math.sin(time.time() * 2.5)
                text = "STAND IN FRONT OF THE MIRROR TO AWAKEN"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 1
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                tx = (frame_w - text_size[0]) // 2
                ty = (frame_h + text_size[1]) // 2
                cv2.putText(dark_bg, text, (tx, ty), font, font_scale, (int(170 * pulse), int(220 * pulse), int(255 * pulse)), thickness, cv2.LINE_AA)
                
                # Blend the fully rendered frame with the dark mirror screen
                frame = cv2.addWeighted(frame, person_opacity, dark_bg, 1.0 - person_opacity, 0)

            # 9. Show the processed frame
            cv2.imshow(window_name, frame)

            # 9. Handle Keyboard Interrupts
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27: # ESC key
                break
                
            elif key == ord('h') or key == ord('H'):
                show_landmarks = not show_landmarks
                print(f"[UI] Show Hand Landmarks: {show_landmarks}")
                
            elif key == ord('p') or key == ord('P'):
                interaction_paused = not interaction_paused
                print(f"[UI] Interaction Paused: {interaction_paused}")
                
            elif key == ord('s') or key == ord('S'):
                # Save screenshot of the output frame
                timestamp = int(time.time())
                ss_path = os.path.join(base_path, "screenshots", f"mirror_screenshot_{timestamp}.png")
                cv2.imwrite(ss_path, frame)
                screenshot_toast_time = time.time()
                print(f"[APP] Saved screenshot to: {ss_path}")
                
            elif key == ord('g') or key == ord('G') or key == ord('r') or key == ord('R'):
                # Trigger portrait generation
                if face_bbox is not None:
                    # Crop face with padding to preserve hairstyle and clothing context
                    fx, fy, fw, fh = face_bbox
                    pad_w = int(fw * 0.3)
                    pad_h = int(fh * 0.4)
                    
                    crop_x1 = max(0, fx - pad_w)
                    crop_y1 = max(0, fy - pad_h)
                    crop_x2 = min(frame_w, fx + fw + pad_w)
                    crop_y2 = min(frame_h, fy + fh + pad_h)
                    
                    face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    
                    if face_crop.size > 0:
                        print("[APP] Captured face region. Triggering AI generation...")
                        portrait_generator.trigger_generation(face_crop)
                        custom_portrait_generated = True
                    else:
                        print("[APP] Error: Face crop area invalid.")
                else:
                    print("[APP] Cannot generate: No face detected in frame. Position your face in front of the camera.")

    finally:
        # 10. Clean up resources
        camera.stop()
        cv2.destroyAllWindows()
        print("[APP] Cleanup complete. Goodbye!")

if __name__ == "__main__":
    main()
