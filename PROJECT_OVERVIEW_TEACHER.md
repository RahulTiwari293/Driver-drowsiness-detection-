## 🚗 Driver Drowsiness Detection System – Teacher’s Overview

This document explains the **goal, architecture, AI models, and file roles** in this project, written from a **teacher’s perspective**. It is meant for students or new developers who want to understand *what* the system does and *how* all the pieces fit together.

---

## 1. What Problem Are We Solving?

**Real-world problem**: Drivers often fall asleep or become drowsy at the wheel, which can cause serious accidents.  

**Goal of this project**:  
Build a system that:
- Watches a driver’s **face and eyes** through a camera.
- Detects if the driver is becoming **drowsy** (eyes staying closed).
- Plays a **loud alarm** to wake the driver up.

The project offers **multiple interfaces**:
- A **desktop GUI** using Tkinter.
- A **web app** using Streamlit that runs in the browser and can access your webcam.
- A **PWA (Progressive Web App)** version of the Streamlit app that can be “installed” like a mobile/desktop app.

---

## 2. High-Level Architecture

Think of the project as three layers:

- **Perception / AI layer**:  
  Detects the face and eyes, computes **EAR (Eye Aspect Ratio)**, and decides whether the driver is drowsy.

- **User interface layer**:  
  Lets the user start/stop detection, shows status, and plays alarms.

- **Support layer**:  
  Provides models, assets, icons, configuration, and documentation.

There is **no separate web API server** (like Flask or Django).  
Instead:
- Tkinter and Streamlit apps **directly call the detection code** inside the same Python process.

---

## 3. AI and Computer Vision Techniques Used

### 3.1 Eye Aspect Ratio (EAR)

The **core idea** is to measure how “open” the eye is using a simple geometric ratio:

\[
\text{EAR} = \frac{d(p_2, p_4) + d(p_3, p_5)}{2 \times d(p_1, p_6)}
\]

Where:
- \(d(\cdot,\cdot)\) is the Euclidean distance between two points.
- \(p_1\)–\(p_6\) are carefully chosen points around the eye.

**Intuition**:
- When the eye is **open**, vertical distances are relatively large → EAR is **high**.
- When the eye is **closing/closed**, vertical distances shrink → EAR is **low**.

The system:
- Sets a **threshold** (e.g., 0.27 in the dlib version, 0.80 in the MediaPipe version).
- Monitors EAR over time.
- If EAR is below the threshold for a certain **duration**, the system decides the driver is **drowsy**.

### 3.2 Dlib 68-Point Face Landmark Model (`blinkDetect.py`)

- Uses a pre-trained **facial landmark detector**:
  - Model file: `models/shape_predictor_68_face_landmarks.dat`
  - Library: `dlib`
- Output: 68 key points on the face (eyes, nose, mouth, jawline, etc.).
- The script `blinkDetect.py`:
  - Finds the face.
  - Extracts eye landmarks (indices 36–41 for left eye, 42–47 for right eye).
  - Computes EAR and applies **blink/drowsiness logic** based on frame counts and time.

### 3.3 MediaPipe Face Mesh (Streamlit Apps)

In the Streamlit web apps:
- Uses **MediaPipe Face Mesh** (Google’s deep-learning model) instead of dlib.
- MediaPipe returns **468 landmarks** on the face.
- The app selects specific indices for each eye and computes EAR using the same formula.

Benefits:
- Cross-platform.
- Works well in browser-based apps via Streamlit.
- No need to manage the dlib model file in the Streamlit environment.

### 3.4 Deep Learning with ResNet50 (Experimental)

Under `models/ML_Models/ResNET+CNN (Tranfer Learning)/`:
- There is a documented project using **ResNet50** (pretrained on ImageNet) as a feature extractor for **eye-state classification**:
  - Input: Eye images.
  - Output: “awake” vs “sleepy”.
  - Trained on the **MRL Eye Dataset** (Kaggle).
  - Achieves around **98.5% validation accuracy**.
- This model is **not yet integrated** into the real-time apps, but it demonstrates how a **deep neural network** can classify drowsiness from still images.

> Teaching note:  
> The production/live apps currently rely on **geometric EAR + dlib/MediaPipe**, while the ResNet50 model is more of an **offline / experimental ML component** that could be integrated later.

---

## 4. Main Execution Paths and How Files Connect

There are three main ways to use the system:

### 4.1 Tkinter Desktop Launchers

- **`main.py`**
  - Creates a modern Tkinter window titled “Driver Drowsiness Detection System”.
  - Buttons:
    - **Face Detection** → runs `face-try.py` (face detection; not shown here).
    - **Blink Detection** → runs `blinkDetect.py` (full drowsiness detection).
  - Has a **light/dark mode switch** and a **Quit** button that also stops the face detection process if it is running.
  - Uses `subprocess.Popen` / `subprocess.call` to start other Python scripts in separate processes.

- **`ui.py`**
  - Shows a simple Tkinter **tabbed interface**:
    - Tab 1: “Live Tracking”.
    - Tab 2: “Session History”.
  - Currently acts as a **prototype**; no logic is attached yet.
  - Intended to display live EAR/drowsiness status and past session statistics.

### 4.2 Classical Drowsiness Detection Script

- **`blinkDetect.py`**
  - Core dlib-based EAR implementation.
  - **Responsibilities**:
    - Open webcam with OpenCV.
    - Calibrate processing speed (seconds per frame).
    - Use dlib landmark model to locate eyes.
    - Compute EAR and determine:
      - When a frame contains a **blink**.
      - When the driver is **drowsy** (eyes closed for longer than a threshold).
    - Start an **audio alarm** (using `playsound`) in a separate thread to avoid freezing the video.
    - Track and print **session statistics** (duration, average EAR, number of alerts, total blinks).
  - This script can be run:
    - Directly from the command line.
    - Indirectly via a Tkinter GUI (e.g., `main.py`).

### 4.3 Lane Detection Demo

- **`lanedetection.py`**
  - Demonstrates **lane detection** using standard computer vision:
    - Reads a driving video.
    - Converts frames to grayscale.
    - Uses Canny edge detection and Hough line transform.
    - Restricts processing to a road-shaped **region of interest**.
    - Draws lane lines on the video.
  - Not integrated with the drowsiness alarm, but conceptually shows **another driver-assistance feature**.

### 4.4 Streamlit Web Application (Browser-Based)

Located in the `streamlit_app/` directory:

- **`streamlit_app.py`** (main web app)
  - Uses **Streamlit** to build a browser-based UI.
  - Uses **streamlit-webrtc** to access the webcam via WebRTC.
  - Uses **MediaPipe Face Mesh** to detect eye landmarks and compute EAR.
  - Applies the same logic as `blinkDetect.py` but with:
    - EAR threshold ≈ 0.80 (different scale due to different landmarks).
    - EAR checked every **2 seconds**.
    - Alarm triggered only if EAR is low **3 times in a row** (≈ 6 seconds of drowsiness).
  - Implements alarm behavior using:
    - `st.session_state` to signal between the video-processing code and the UI.
    - `st.audio` to play `alarm.mp3` for 10 seconds.
    - `st.rerun()` to keep the alarm active over time.

- **`streamlit_app_pwa.py`** (PWA-enhanced app)
  - Extends the same drowsiness logic with extra **PWA support**:
    - Injects `<meta>` tags and a **web app manifest** (title, icons, colors).
    - Registers a **service worker** for caching the app and enabling offline support.
    - Shows an **“Install App”** prompt/button using the `beforeinstallprompt` event.
    - Includes a small guide in the UI explaining how to install the app on mobile and desktop.
  - Designed to be deployed with HTTPS so users can install it like a native app.

> Teaching note:  
> In Streamlit, the **“backend” and “frontend” are in the same file**. The code that processes frames (AI) and the code that renders buttons/text both live together in the Streamlit script.

---

## 5. Support Files and Utilities

### 5.1 Models and Assets

- **`models/shape_predictor_68_face_landmarks.dat`**
  - dlib’s pre-trained facial landmark model used by `blinkDetect.py`.

- **`models/haarcascade_frontalface_default.xml`**
  - OpenCV Haar cascade model for frontal face detection.
  - Likely used in `face-try.py` for basic face detection/tracking.

- **Alarm sounds**
  - `alarm.wav` (root): used by classical scripts (e.g., `blinkDetect.py`).
  - `streamlit_app/alarm.mp3`: used by Streamlit apps for web audio playback.

### 5.2 PWA-Specific Files (`streamlit_app/`)

- **`generate_icons.py`**
  - Uses Pillow to generate **multiple icon sizes** (72×72 to 512×512).
  - Draws:
    - A red gradient circle.
    - A stylized eye.
    - The text **“DDD”** on larger icons.

- **`manifest.json`**
  - Describes the PWA:
    - Name, short name.
    - Start URL.
    - Theme color and background color.
    - List of icons and sizes.

- **`sw.js`**
  - Service worker script for:
    - Caching.
    - Handling network requests.
    - Providing basic offline support.

- **`offline.html`**
  - A simple offline page shown if the user loses network and the app cannot fully load.

- **`test_pwa_setup.py`**
  - “Health check” script for the PWA:
    - Verifies `manifest.json`, `sw.js`, `offline.html`, `streamlit_app_pwa.py`, `.streamlit/config.toml`.
    - Validates manifest JSON structure and required fields.
    - Ensures all icons exist at the required sizes.
    - Confirms Pillow and Streamlit are installed.

### 5.3 Documentation and Requirements

- **`DEPLOYMENT.md`**
  - Explains how to run/deploy the PWA-enabled Streamlit app:
    - Locally.
    - On Streamlit Cloud.
    - On Heroku.
    - With Docker.

- **`TUTORIAL.md`**
  - A **beginner-friendly tutorial** focused mainly on the **Streamlit app**:
    - Explains EAR, face landmarks, MediaPipe, Streamlit, and WebRTC.
    - Walks step-by-step through the `streamlit_app.py` code.
  - This complements the current overview; `TUTORIAL.md` is more like a lesson, while this file is a **project map**.

- **`requirements.txt`**
  - Lists all Python packages needed:
    - `opencv-python`, `dlib`, `numpy`, `scipy`, `playsound`, `matplotlib`.
    - `streamlit`, `streamlit-webrtc`, `mediapipe`.
    - `Pillow` (for PWA icons), `aiofiles` (for async file serving).
  - Includes platform-specific notes and troubleshooting tips (e.g., how to install dlib on different OSes).

---

## 6. How the “Backend” and Streamlit Work Together

From a teaching standpoint, it’s helpful to clarify:

- There is **no separate HTTP API** like “/predict” or “/drowsiness”.
- Instead:
  - The **Streamlit process**:
    - Receives video frames via WebRTC.
    - Passes them to the `DrowsinessDetector` (which runs the AI logic).
    - Draws annotations (EAR, DROWSY text) on the frames.
    - Uses `st.session_state` to coordinate alarms with the main UI.

In other words:
- **Streamlit = UI + controller + AI all in one process**.
- WebRTC (via `streamlit-webrtc`) is the “bridge” between the browser’s camera and the Python code.

---

## 7. Suggested Learning Path for Students

If you are teaching or learning from this project, a good progression is:

1. **Run the Streamlit App**
   - Install dependencies with `pip install -r requirements.txt`.
   - `cd streamlit_app`.
   - `streamlit run streamlit_app.py`.
   - Understand the basic UI and alarm behavior.

2. **Study EAR and Landmarks**
   - Look at how EAR is computed in `streamlit_app.py` and `blinkDetect.py`.
   - Relate the math to drawings of the eye.

3. **Explore the Tkinter Version**
   - Run `python main.py`.
   - See how `blinkDetect.py` is launched and how its OpenCV window behaves.

4. **Examine the Classical vs MediaPipe Pipelines**
   - Compare `blinkDetect.py` (dlib) and `streamlit_app.py` (MediaPipe).
   - Notice what is shared (EAR logic) and what is different (landmark sources).

5. **Dive into the ResNet50 Model Docs**
   - Read `models/ML_Models/ResNET+CNN (Tranfer Learning)/readme.md`.
   - Understand how a deep neural network can classify eye states from images.

6. **Learn about PWAs**
   - Read `DEPLOYMENT.md` and inspect `streamlit_app_pwa.py`, `generate_icons.py`, `manifest.json`, and `sw.js`.
   - Practice installing the app on a phone or desktop browser.

---

## 8. Summary

- The **central idea** of this project is to use **eye openness (EAR)** to detect drowsiness and raise **audio alerts**.
- Multiple implementations (dlib-based script, MediaPipe-based Streamlit app) show different ways to build the same core feature:
  - Desktop GUI (Tkinter).
  - Browser app (Streamlit + WebRTC).
  - Installable PWA.
- Experimental **deep-learning models (ResNet50)** demonstrate how to move from geometric rules (EAR) to learned classifiers.

This file should give you a **map of the project**. For a line-by-line explanation of the Streamlit app, see `TUTORIAL.md`. For model details, see the readmes under `models/ML_Models/`.


