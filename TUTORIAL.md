# 🚗 Driver Drowsiness Detection System - Complete Beginner's Guide

Welcome! This guide will teach you everything about this project, even if you're brand new to coding. We'll go step by step, explaining every concept.

---

## 📚 Table of Contents

1. [What Does This Project Do?](#what-does-this-project-do)
2. [Project Structure](#project-structure)
3. [Key Concepts You Need to Know](#key-concepts)
4. [How the Code Works - Step by Step](#how-the-code-works)
5. [The Main File Explained](#streamlit-app-explained)
6. [Understanding Each Part](#understanding-each-part)

---

## 🎯 What Does This Project Do?

This system **detects if a driver is getting drowsy** by watching their eyes through a webcam. If it detects drowsiness, it plays an alarm to wake them up.

**Real-world use**: This could save lives by preventing accidents caused by drowsy driving!

---

## 📁 Project Structure

```
Driver-Drowsiness-Detection-System/
├── streamlit_app/              # Web version (what you're using!)
│   ├── streamlit_app.py       # Main web app file ⭐
│   ├── streamlit_app_pwa.py   # PWA version (installable app)
│   └── alarm.mp3              # Alarm sound file
├── blinkDetect.py             # Desktop version (older)
├── models/                     # AI models for face detection
│   └── shape_predictor_68_face_landmarks.dat  # Face landmark detector
├── alarm.wav                   # Another alarm sound
└── requirements.txt            # List of needed Python packages
```

**You're currently using**: `streamlit_app/streamlit_app.py` - the modern web version!

---

## 🧠 Key Concepts You Need to Know

### 1. **What is EAR (Eye Aspect Ratio)?**

EAR is a **number that tells us how open or closed your eyes are**.

- **High EAR (like 0.90)** = Eyes wide open ✅
- **Low EAR (like 0.70)** = Eyes closing or closed 😴

**How it's calculated**:
```
EAR = (vertical distance 1 + vertical distance 2) / (2 × horizontal distance)
```

![Eye landmarks visualization](../eye.PNG)

When you close your eyes, the vertical distances get smaller, so EAR decreases!

### 2. **Face Landmarks**

These are **specific points on your face** that the computer can detect:
- 68 points total on the face
- Points 36-41: Left eye
- Points 42-47: Right eye

The computer uses these points to calculate EAR.

### 3. **MediaPipe**

This is Google's **AI library** that finds faces and facial landmarks in real-time. It's like having a tiny AI assistant that can "see" faces!

### 4. **Streamlit**

A Python library that lets you create **web apps** easily. Instead of writing HTML/CSS/JavaScript, you write Python and it creates a website automatically!

### 5. **WebRTC**

Technology that lets websites access your **webcam** directly in the browser.

---

## 🔍 How the Code Works - Step by Step

Let me explain the **flow** of how this system works:

```mermaid
graph TD
    A[Start Webcam] --> B[Capture Video Frame]
    B --> C[Detect Face using MediaPipe]
    C --> D[Find Eye Landmarks]
    D --> E[Calculate EAR]
    E --> F{Is EAR < 0.80?}
    F -->|Yes| G[Increment Counter]
    F -->|No| H[Reset Counter]
    G --> I{Counter >= 3?}
    I -->|Yes| J[🚨 PLAY ALARM!]
    I -->|No| B
    H --> B
    J --> B
```

### The Process in Plain English:

1. **Camera turns on** and starts recording you
2. **Every 2 seconds**, the system:
   - Takes a snapshot (frame) from the camera
   - Uses AI to find your face
   - Finds the exact points around your eyes
   - Calculates EAR (how open your eyes are)
3. **If EAR < 0.80** (eyes closing):
   - Adds 1 to a counter
4. **If this happens 3 times in a row** (6 seconds total):
   - **ALARM PLAYS!** 🔔
5. **If eyes open** (EAR >= 0.80):
   - Counter resets to 0

---

## 📝 The Main File Explained

Let's go through `streamlit_app.py` section by section:

### Part 1: Imports (Lines 1-10)

```python
import streamlit as st          # Creates the web interface
import cv2                      # Computer vision (processes images)
import mediapipe as mp          # Google's face detection AI
import numpy as np              # Math operations on arrays
from streamlit_webrtc import webrtc_streamer  # Webcam access
import time                     # Track time
from pathlib import Path        # Handle file paths
```

**What are imports?** Think of them as "tools" you're borrowing. Like borrowing a hammer from a friend instead of making your own!

### Part 2: Settings (Lines 12-21)

```python
EAR_THRESHOLD = 0.80                    # If EAR goes below this, eyes are "closed"
EAR_CALCULATION_INTERVAL = 2.0          # Check eyes every 2 seconds
LOW_EAR_TRIGGER_COUNT = 3               # Need 3 low readings to trigger alarm

APP_DIR = Path(__file__).resolve().parent     # Where this file is located
ALARM_MP3_PATH = APP_DIR / "alarm.mp3"        # Path to alarm sound
```

**Why these numbers?**
- **0.80**: Through testing, we found this is a good threshold
- **2 seconds**: Checking too often wastes computer power
- **3 times**: Prevents false alarms (like blinking)

### Part 3: Helper Functions (Lines 23-37)

#### Function 1: Calculate Distance

```python
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))
```

**What it does**: Calculates the distance between two points (like measuring with a ruler).

**Example**: 
- Point 1 is at (10, 20)
- Point 2 is at (15, 25)
- Distance = √[(15-10)² + (25-20)²] = √[25 + 25] = 7.07

#### Function 2: Calculate EAR

```python
def calculate_ear(landmarks, eye_indices):
    # Get 6 points around the eye
    p1, p2 = landmarks[eye_indices[1]], landmarks[eye_indices[5]]
    p3, p4 = landmarks[eye_indices[2]], landmarks[eye_indices[4]]
    p5, p6 = landmarks[eye_indices[0]], landmarks[eye_indices[3]]

    # Calculate vertical distances
    vertical1 = euclidean(p2, p4)
    vertical2 = euclidean(p3, p5)
    
    # Calculate horizontal distance
    horizontal = euclidean(p1, p6)

    # EAR formula
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear
```

**Visual explanation**:
```
      p2
      |
p1 ---+--- p6  (horizontal distance)
      |
      p4
```

When eyes close, vertical distances shrink, making EAR smaller!

### Part 4: The Main Detection Class (Lines 39-103)

This is the **brain** of the system!

```python
class DrowsinessDetector(VideoTransformerBase):
    def __init__(self):
        # Set up face detection AI
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(refine_landmarks=True)
        
        # Initialize tracking variables
        self.last_calculation_time = time.time()    # When did we last check?
        self.last_ear_value = None                  # Last EAR we calculated
        self.low_ear_count = 0                      # How many low EARs in a row?
        self.drowsy = False                         # Is person drowsy?
```

**What's a class?** Think of it as a **blueprint for a robot**. This robot's job is to detect drowsiness!

**The `__init__` method** is like the robot's "birth" - it sets up everything the robot needs to work.

#### The Transform Method - Where Magic Happens!

```python
def transform(self, frame):
    # This runs for EVERY video frame (30-60 times per second!)
    
    # Step 1: Convert frame to format AI can understand
    img = frame.to_ndarray(format="bgr24")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Step 2: Find face landmarks using MediaPipe AI
    results = self.face_mesh.process(img_rgb)
    
    # Step 3: Check if 2 seconds have passed
    current_time = time.time()
    time_since_last_calc = current_time - self.last_calculation_time
    should_calculate = time_since_last_calc >= 2.0
    
    # Step 4: If face detected...
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Get image dimensions
            h, w, _ = img.shape
            
            # Convert landmarks to pixel coordinates
            landmarks = [(int(l.x * w), int(l.y * h)) 
                        for l in face_landmarks.landmark]
            
            # Eye landmark indices (specific points around eyes)
            left_eye = [362, 385, 387, 263, 373, 380]
            right_eye = [33, 160, 158, 133, 153, 144]
            
            # Step 5: Calculate EAR (only every 2 seconds)
            if should_calculate:
                left_ear = calculate_ear(landmarks, left_eye)
                right_ear = calculate_ear(landmarks, right_eye)
                ear = (left_ear + right_ear) / 2.0  # Average of both eyes
                
                self.last_ear_value = ear
                self.last_calculation_time = current_time
                
                # Step 6: Check if eyes are closing
                if ear < 0.80:
                    self.low_ear_count += 1  # Increment counter
                else:
                    self.low_ear_count = 0   # Reset counter
                    self.drowsy = False
                
                # Step 7: Trigger alarm if 3 low readings
                if self.low_ear_count >= 3:
                    self.drowsy = True
                    st.session_state.alarm_trigger = time.time()
                    print(f"DROWSINESS DETECTED! EAR: {ear:.3f}")
            
            # Step 8: Draw text on video
            if self.drowsy:
                cv2.putText(img, "DROWSY!", (30, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            else:
                cv2.putText(img, f"EAR: {self.last_ear_value:.2f}", (30, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return img  # Return the modified frame with text
```

**Key insight**: This function runs 30-60 times per second, but only calculates EAR every 2 seconds to save computer power!

### Part 5: The Web Interface (Lines 105-195)

```python
# Configure the web page
st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗"
)

# Display title and description
st.title("🚗 Driver Drowsiness Detection")
st.markdown("Detects eye closure and triggers an audio alert")

# Show settings to user
st.info(
    f"💡 Alarm triggers when EAR < 0.80 for 3 consecutive times "
    f"(checked every 2 seconds)."
)

# Create test alarm button
if st.button("🔔 Test Alarm"):
    st.session_state.alarm_playing = True
    st.session_state.alarm_start_time = time.time()

# Play alarm if triggered
if st.session_state.alarm_playing:
    st.warning("🚨 ALARM PLAYING!")
    st.audio(str(ALARM_MP3_PATH), autoplay=True)
    # Keep playing for 10 seconds
    time.sleep(0.5)
    st.rerun()

# Start the webcam
webrtc_streamer(
    key="drowsiness-app",
    video_processor_factory=create_detector,
    media_stream_constraints={"video": True, "audio": False}
)
```

---

## 🔧 Understanding Each Part

### Why Check Every 2 Seconds?

**Problem**: Checking every frame (60 times/second) would:
- Use too much computer power
- Generate too much data
- Slow down the app

**Solution**: Check every 2 seconds - still fast enough to detect drowsiness!

### Why 3 Consecutive Times?

**Problem**: A single blink might trigger false alarm

**Solution**: Require 3 low readings (6 seconds total) - this means eyes are truly closing, not just blinking!

### How Does the Alarm Work?

1. **Test button clicked** OR **drowsiness detected**
2. Sets `alarm_playing = True`
3. Streamlit plays `alarm.mp3` with `autoplay=True`
4. Uses `st.rerun()` to refresh page every 0.5 seconds
5. Keeps playing for 10 seconds
6. Then stops and resets

---

## 🎓 Key Programming Concepts Used

### 1. **Variables**
```python
EAR_THRESHOLD = 0.80  # Stores a number
drowsy = False        # Stores true/false
```
Think of variables as **labeled boxes** that hold information.

### 2. **Functions**
```python
def calculate_ear(landmarks, eye_indices):
    # Code here
    return ear
```
Functions are **reusable recipes**. Give them ingredients (inputs), get a dish (output)!

### 3. **Classes**
```python
class DrowsinessDetector:
    def __init__(self):
        # Setup
    def transform(self, frame):
        # Process frame
```
Classes are **blueprints** for creating objects with specific behaviors.

### 4. **Conditionals (if/else)**
```python
if ear < 0.80:
    # Eyes closing
else:
    # Eyes open
```
Makes **decisions** based on conditions.

### 5. **Loops**
```python
for face_landmarks in results.multi_face_landmarks:
    # Process each face
```
Repeats code for **each item** in a list.

---

## 🚀 How to Run This Project

1. **Install Python** (version 3.7-3.10)
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the app**:
   ```bash
   cd streamlit_app
   streamlit run streamlit_app.py
   ```
4. **Open browser** to http://localhost:8501
5. **Allow camera access**
6. **Test it!**

---

## 🎯 Summary

This project uses:
- **MediaPipe AI** to find your face and eyes
- **EAR calculation** to measure how open your eyes are
- **Time-based checking** (every 2 seconds)
- **Counter logic** (3 consecutive low readings)
- **Streamlit** to create a web interface
- **Audio playback** to alert you

**The core idea**: If your eyes stay mostly closed for 6 seconds, you're probably drowsy, so play an alarm!

---

## 📚 Want to Learn More?

- **Python basics**: [python.org/about/gettingstarted](https://python.org/about/gettingstarted)
- **Computer Vision**: [opencv.org](https://opencv.org)
- **MediaPipe**: [google.github.io/mediapipe](https://google.github.io/mediapipe)
- **Streamlit**: [streamlit.io](https://streamlit.io)

---

**Questions?** Feel free to ask! You now understand how this drowsiness detection system works! 🎉
