# Aura — Visual AI Companion (MediaPipe 3D + Hindi / Hinglish / English)

A full-stack Visual AI companion built with Python and HTML5. It tracks **3D facial landmarks**, **head nods/shakes**, **eye blinks**, **eye contact**, **motion**, and **facial emotions**, then talks back in a matching mood in **Hinglish**, **Hindi (हिंदी)**, or **English**.

## Project Structure

```text
visual_ai_companion/
├── app.py                 # FastAPI backend (MediaPipe 3D + OpenCV + DeepFace + Gemini/offline chat)
├── face_tracker.py        # MediaPipe Face Landmarker module (head pose, nod/shake, blink, eye contact)
├── templates/
│   └── index.html         # HTML5/CSS/JS UI (3D landmark overlay, blinking SVG avatar, voice I/O)
├── requirements.txt       # Python dependencies
└── README.md              # Setup and architecture guide
```

## Quick Start

1. **Create and activate a Python virtual environment (Python 3.10+):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the MediaPipe Face Landmarker model (`face_landmarker.task`):**
   ```bash
   python face_tracker.py --download-model
   ```
   This saves `models/face_landmarker.task` automatically from `litert-community/MediaPipe-FaceLandmarker`. Without the model file, the app gracefully falls back to OpenCV/DeepFace.

4. **Optional — Add your Gemini API key for live multilingual AI conversation:**
   ```bash
   # Windows PowerShell:
   $env:GEMINI_API_KEY="your_api_key_here"
   # macOS / Linux:
   export GEMINI_API_KEY="your_api_key_here"
   ```

5. **Run the server:**
   ```bash
   uvicorn app:app --reload
   ```

6. **Open in Chrome or Edge:**
   Visit `http://127.0.0.1:8000`, pick your language (`Hinglish`, `हिंदी`, or `English`), and click **Start Camera**.

## Official Documentation & Libraries Used

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) — 478 3D face landmarks, 52 ARKit blendshapes, and transformation matrices
- [FastAPI](https://fastapi.tiangolo.com/) — Async Python web framework
- [OpenCV-Python](https://pypi.org/project/opencv-python/) — Real-time motion and fallback face detection
- [DeepFace](https://github.com/serengil/deepface) — 7-class facial emotion recognition
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai) — Multilingual mood-conditioned conversation
- [Web Speech API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API) — Browser speech-to-text (`hi-IN` / `en-IN`) and text-to-speech
