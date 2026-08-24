import os
import time
import threading
import cv2
import numpy as np
import urllib.request
from PIL import Image
import io

class PortraitGenerator:
    """
    Generates stylized Ghibli-inspired portraits from a webcam frame crop.
    Runs asynchronously in a background thread to prevent webcam freezing.
    """
    def __init__(self, base_path):
        self.base_path = base_path
        self.output_dir = os.path.join(base_path, "assets", "generated_portraits")
        
        self.current_portrait = None
        self.is_generating = False
        self.status_message = "READY"
        self.lock = threading.Lock()
        
        # Setup OpenCV Gender Net if available
        self.gender_net = None
        try:
            proto_path = os.path.join(base_path, "assets", "fallback", "gender_deploy.prototxt")
            model_path = os.path.join(base_path, "assets", "fallback", "gender_net.caffemodel")
            if os.path.exists(proto_path) and os.path.exists(model_path):
                self.gender_net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
        except Exception as e:
            print(f"[PORTRAIT] Could not load gender model: {e}")
        
        # Load the default fallback portrait on startup
        self._load_fallback()

    def _load_fallback(self, gender="unknown"):
        """
        Loads the fallback portrait and applies a circular vignette if it lacks alpha.
        """
        # Determine fallback path based on gender
        if gender == "Male":
            fallback_path = os.path.join(self.base_path, "assets", "fallback", "fallback_male.jpg")
        elif gender == "Female":
            fallback_path = os.path.join(self.base_path, "assets", "fallback", "fallback_female.jpg")
        else:
            fallback_path = os.path.join(self.base_path, "assets", "fallback", "fallback_portrait.png")
            
        if os.path.exists(fallback_path):
            img = cv2.imread(fallback_path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.shape[2] == 3:
                    # Apply circular vignette to convert solid background to transparent
                    img = self.apply_circular_vignette(img)
                with self.lock:
                    self.current_portrait = img
                print(f"[PORTRAIT] Loaded fallback portrait from: {fallback_path}")
                return
        
        # Create a dummy colored circle placeholder if even fallback is missing
        print("[PORTRAIT] Fallback image missing. Generating solid placeholder...")
        dummy = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.circle(dummy, (200, 200), 180, (120, 200, 255), -1) # Gold circle
        cv2.putText(dummy, "Ghibli Fallback", (70, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        with self.lock:
            self.current_portrait = self.apply_circular_vignette(dummy)

    def _detect_gender(self, face_crop):
        if self.gender_net is None or face_crop.size == 0:
            return "unknown"
        try:
            MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
            gender_list = ['Male', 'Female']
            blob = cv2.dnn.blobFromImage(face_crop, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            self.gender_net.setInput(blob)
            gender_preds = self.gender_net.forward()
            gender = gender_list[gender_preds[0].argmax()]
            return gender
        except Exception as e:
            print(f"[PORTRAIT] Gender detection failed: {e}")
            return "unknown"

    def apply_circular_vignette(self, img):
        """
        Applies a soft-edged circular vignette mask to BGR images,
        returning a transparent BGRA image suitable for floating overlays.
        """
        h, w = img.shape[:2]
        # Create a 4-channel image
        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        
        # Draw a solid white circle in the center of a black mask
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        radius = int(min(w, h) * 0.46)
        cv2.circle(mask, center, radius, 255, -1)
        
        # Blur the mask to get soft feather edges
        mask = cv2.GaussianBlur(mask, (25, 25), 0)
        
        # Assign to alpha channel
        rgba[:, :, 3] = mask
        return rgba

    def get_portrait(self):
        """
        Thread-safe retrieval of the active portrait.
        """
        with self.lock:
            return self.current_portrait.copy() if self.current_portrait is not None else None

    def reset_portrait(self):
        """
        Resets the active portrait back to the default fallback image.
        """
        self._load_fallback()

    def trigger_generation(self, face_crop):
        """
        Launches the portrait generation thread.
        """
        if self.is_generating:
            print("[PORTRAIT] Already generating in background. Please wait.")
            return False
            
        self.is_generating = True
        self.status_message = "GENERATING..."
        
        # Run background generation thread
        thread = threading.Thread(target=self._generate_background, args=(face_crop,), daemon=True)
        thread.start()
        return True

    def _generate_background(self, face_crop):
        """
        Executes the API calls or fallback in a background thread.
        """
        try:
            # 1. Check for API keys in the environment
            replicate_token = os.environ.get("REPLICATE_API_TOKEN")
            gemini_key = os.environ.get("GEMINI_API_KEY")
            
            # Load from .env if present
            if not replicate_token or not gemini_key:
                from dotenv import load_dotenv
                load_dotenv()
                replicate_token = os.environ.get("REPLICATE_API_TOKEN")
                gemini_key = os.environ.get("GEMINI_API_KEY")

            success = False
            generated_img = None
            
            # Scenario A: Replicate API is configured (Primary img2img)
            if replicate_token:
                print("[PORTRAIT] Replicate API key detected. Running face-to-many img2img...")
                generated_img = self._generate_via_replicate(face_crop, replicate_token)
                if generated_img is not None:
                    success = True

            # Scenario B: Gemini API is configured (Multimodal analysis + Imagen 3)
            elif gemini_key and not success:
                print("[PORTRAIT] Gemini API key detected. Running Gemini-Imagen pipeline...")
                generated_img = self._generate_via_gemini(face_crop, gemini_key)
                if generated_img is not None:
                    success = True

            # Scenario C: No API keys -> Fallback Mode
            if not success:
                print("[PORTRAIT] No API keys configured or API failed. Loading Ghibli Fallback...")
                gender = self._detect_gender(face_crop)
                print(f"[PORTRAIT] Detected gender for fallback: {gender}")
                time.sleep(1.5) # Simulate processing delay for realistic UX
                self._load_fallback(gender)
                self.status_message = "FALLBACK USED"
            else:
                # Save generated image with timestamp
                timestamp = int(time.time())
                save_path = os.path.join(self.output_dir, f"portrait_{timestamp}.png")
                
                # Apply vignette mask to generated BGR image
                processed_img = self.apply_circular_vignette(generated_img)
                cv2.imwrite(save_path, processed_img)
                
                with self.lock:
                    self.current_portrait = processed_img
                self.status_message = "SUCCESS"
                print(f"[PORTRAIT] Stylized portrait generated and saved to: {save_path}")

        except Exception as e:
            print(f"[PORTRAIT] Error during generation: {e}")
            self.status_message = "ERROR"
            self._load_fallback()
        finally:
            self.is_generating = False

    def _generate_via_replicate(self, face_crop, token):
        """
        Sends cropped face to Replicate fofr/face-to-many model.
        """
        try:
            import replicate
            client = replicate.Client(api_token=token)
            
            # Encode face crop to memory JPEG bytes
            ret, buf = cv2.imencode(".jpg", face_crop)
            if not ret:
                return None
            
            # Create a bytes-io stream representing the file
            img_stream = io.BytesIO(buf.tobytes())
            
            # Run model
            # Style can be Video game, 3D, Emoji, Pixel art, Claymation, Toy
            output = client.run(
                "fofr/face-to-many:edc6439ac55af138defbca7c472b38bcdd62c61797e8e0c2fae88696cd8afb25",
                input={
                    "image": img_stream,
                    "style": "3D",
                    "prompt": "a whimsical Studio Ghibli-inspired anime portrait of a smiling person, warm colors, detailed, hand-drawn, Miyazaki style",
                    "prompt_strength": 4.5,
                    "denoising_strength": 0.6,
                    "instant_id_strength": 1.0
                }
            )
            
            if output and isinstance(output, list) and len(output) > 0:
                img_url = output[0]
                # Download the image bytes
                req = urllib.request.Request(img_url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req) as response:
                    img_data = response.read()
                
                # Decode image bytes to OpenCV image
                nparr = np.frombuffer(img_data, np.uint8)
                return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
        except Exception as e:
            print(f"[PORTRAIT] Replicate API call failed: {e}")
            return None

    def _generate_via_gemini(self, face_crop, key):
        """
        Uses Gemini Flash to describe the face, then Imagen 3 to generate portrait.
        """
        try:
            from google import genai
            from google.genai import types
            
            client = genai.Client(api_key=key)
            
            # Convert CV2 BGR to PIL Image
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_crop)
            
            # 1. Analyze and describe face using Gemini Flash
            print("[PORTRAIT] Running facial analysis...")
            analysis_prompt = (
                "Identify this person's gender as either male or female. Then describe their key facial features, approximate age, hairstyle (color, style, length), "
                "skin tone, clothing color/style, expression, and any accessories (like glasses) in a single concise sentence. "
                "Format the start as: 'a [expression] [male/female] with ...'"
            )
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[pil_img, analysis_prompt]
            )
            
            face_description = response.text.strip()
            print(f"[PORTRAIT] Facial description: {face_description}")
            
            # 2. Generate Ghibli illustration using Imagen 3
            print("[PORTRAIT] Generating Ghibli illustration with Imagen 3...")
            imagen_prompt = (
                f"A whimsical Studio Ghibli-inspired anime portrait of {face_description}. "
                "Soft dreamy pastel lighting, hand-drawn digital illustration, Hayao Miyazaki anime style, "
                "warm colors, flat shading, clean ink outlines, nostalgic magical atmosphere, high quality anime screencap, white background."
            )
            
            result = client.models.generate_images(
                model='imagen-3.0-generate-002',
                prompt=imagen_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/png",
                    aspect_ratio="1:1"
                )
            )
            
            if result.generated_images:
                img_bytes = result.generated_images[0].image.image_bytes
                nparr = np.frombuffer(img_bytes, np.uint8)
                return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
        except Exception as e:
            print(f"[PORTRAIT] Gemini/Imagen API call failed: {e}")
            return None
