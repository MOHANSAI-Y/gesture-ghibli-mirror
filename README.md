# Gesture Ghibli Mirror 🎨✨

**Gesture Ghibli Mirror** is a real-time, webcam-based interactive AI application that lets you summon a Ghibli-inspired portrait of yourself in the palm of your hand! 

By tracking your face and hand gestures, the application overlays a personalized, whimsical Ghibli character inside the space between your fingers. Pinching your fingers closed shrinks or hides the portrait, spreading your fingers expands the portrait, and moving your hand moves the portrait. The application features stunning visual effects, including custom glassmorphism HUD elements, animated borders, particle sparkles, and smooth fade transitions.

---

## Features 🚀

- 📹 **Threaded Webcam Capture**: Non-blocking frame reader for maximum, lag-free responsiveness.
- 🖐️ **MediaPipe Gesture Tracking**: Real-time tracking of fingers to detect midpoints and distance.
- 🧚 **Magical Visual Effects**:
  - **Fade Transitions**: Soft opacity transitions when the portrait appears or vanishes.
  - **Radial Glow**: A golden aura floating behind the portrait.
  - **Pulsing Border**: An animated, futuristic magical crop border around the image.
  - **Sparkle Particle System**: Magical floating sparkles spawning from the edges of the portrait.
- 🧠 **Dual AI Generation Backends**:
  - **Gemini Method**: Analyzes the face crop with `gemini-2.5-flash` to extract attributes, then uses `imagen-3.0-generate-002` to generate the stylized Ghibli character.
  - **Replicate Method**: Uses the `fofr/face-to-many` identity-preserving stylization model.
  - **Fallback Mode**: Instant load of a beautiful pre-generated Ghibli portrait when no API keys are present.
- 🖥️ **Mock Simulation Mode**: Allows full testing of gestures, tracking, overlays, and effects without requiring a webcam or API keys!

---

## Installation 🛠️

MediaPipe does not currently support Python 3.13. Please use Python 3.12 to set up the project.

1. **Create a Python 3.12 Virtual Environment:**
   ```bash
   py -3.12 -m venv .venv
   ```

2. **Activate the Virtual Environment:**
   * **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   * **Windows (Cmd):**
     ```cmd
     .venv\Scripts\activate.bat
     ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage 🎮

### Standard Mode (With Webcam)
Start the application using your physical webcam:
```bash
python main.py
```
*Note: If you have multiple cameras, select another index by passing `--camera-idx 1`.*

### Mock Simulation Mode (No Webcam / Headless testing)
Test the entire application flow, skeleton tracking, and visual overlays using a simulated, animated camera feed:
```bash
python main.py --mock
```

---

## Keyboard Controls 🎹

- **`G` / `R`**: Capture your face and generate/regenerate the AI portrait.
- **`S`**: Save a screenshot of the mirror to the `screenshots/` directory.
- **`H`**: Show or hide the hand landmark visual skeleton.
- **`P`**: Pause or resume the Ghibli portrait gesture overlay.
- **`ESC`**: Exit the application safely.

---

## API Configuration (Optional) 🔑

To enable personalized AI character generation, create a `.env` file in the project root:

```env
# Option A: Gemini Developer API Key (Recommended)
GEMINI_API_KEY=your_gemini_api_key_here

# Option B: Replicate API Token
REPLICATE_API_TOKEN=your_replicate_token_here
```
If neither key is supplied, the application automatically runs in Fallback Mode, utilizing the included high-quality default Ghibli traveler portrait.
