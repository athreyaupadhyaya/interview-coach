# 🎤 Intelligent AI Interview Coach

**Computer Vision + Speech Analysis + Large Language Models**

Practise interview answers on video and get feedback on **what you said** (content) and **how you said it** (delivery): eye contact, posture, speaking pace, filler words and pauses.

**🔗 Live app:** https://interview-coach-athreya.streamlit.app

![Report card](images/report_nervous.png)

---

## How it works

    Video upload
       ├── 👀 Vision  (OpenCV + MediaPipe)  → eye contact, smile, posture, face touching
       ├── 👂 Speech  (faster-whisper)      → transcript, pace, fillers, pauses
       └── 🧠 Content (Google Gemini)       → rubric scores, missing points, a stronger answer
                         ↓
       Report card: Overall = 50% content + 50% delivery

1. **Question:** Gemini generates a role-specific question with key points (or you type your own).
2. **Vision:** frames are sampled at 5 fps. MediaPipe **FaceLandmarker** (478 landmarks, 52 blendshapes, head pose) and **PoseLandmarker** (shoulders, wrists) run in a single pass.
   - *Eye contact* = face found, head yaw < 15°, pitch < 20°, eyes open, and eye gaze not looking down or sideways
   - *Posture* = shoulder tilt, head movement, hands near the face
3. **Speech:** faster-whisper (`small.en`, int8 on CPU) with word timestamps. A filler-word prompt keeps "um" and "uh" in the transcript instead of cleaning them out.
4. **Content:** only the **text transcript** is sent to Gemini, which returns **structured JSON** (Pydantic schema) with 5 rubric scores, strengths, missing points, improvements and an improved 80–120-word answer.
5. **Scoring:** transparent rules turn delivery metrics into 0–10 scores (eye contact 30%, pace 20%, fillers 20%, pauses 15%, composure 15%).

## Results on test recordings

I recorded the same answer three ways:

| Recording | Eye contact | Pace | Fillers/min | Content | Delivery | Overall |
|---|---|---|---|---|---|---|
| **Good** (confident) | 89.7% | 166 wpm | 1.2 | 4 | **9.8** | **6.9** |
| **Nervous** | 41.8% | 132 wpm | 7.1 | **6** | 5.4 | 5.7 |
| **Distracted** | 44.9% | 76 wpm | 5.9 | 5 | 4.8 | 4.9 |

**Key finding:** the best-delivered answer had the **weakest content**, while the nervous one covered more technical points. Delivery and content don't always agree, which is why the coach measures both.

![Good delivery, weak content](images/report_good.png)

**Speech timeline** (pace against the 120–160 wpm target band, pauses in red, fillers as ×):

![Speech timeline](images/speech_timeline.png)

## What I learned
- **Gaze, not head pose, separates good from poor eye contact.** Head yaw stayed under 15° in 87–100% of frames for all three videos; MediaPipe's eye blendshapes made the difference.
- **Not every metric is usable.** Slouching can't be judged from a front-facing camera, so it is measured but not scored.
- **Whisper removes fillers by default.** A short prompt full of "um" and "uh" keeps them in the transcript.
- **LLM grades vary slightly.** The same answer scored [5, 4, 4] across 3 runs (±1), so scores are labelled approximate and the written feedback is the focus.
- **Production details matter:** retries with model fallback for API overloads (503/429), cached models, and deleting uploaded videos straight after analysis.

## Tech stack
| Area | Tools |
|---|---|
| Computer vision | OpenCV, MediaPipe Tasks (FaceLandmarker, PoseLandmarker) |
| Speech | faster-whisper, PyAV |
| LLM | Google Gemini (`google-genai`), Pydantic structured output |
| Data and charts | NumPy, Pandas, Matplotlib |
| App | Streamlit, Streamlit Community Cloud |

## Project structure

    interview-coach/
    ├── app.py                 # Streamlit app
    ├── coach/
    │   ├── vision.py          # eye contact, expression, posture
    │   ├── speech.py          # transcription, pace, fillers, pauses, timeline
    │   ├── llm.py             # Gemini questions + grading
    │   └── scoring.py         # delivery scores + coaching tips
    ├── models/                # MediaPipe .task models
    ├── notebooks/             # 01–06: step-by-step exploration and tests
    ├── images/                # screenshots and charts
    ├── requirements.txt
    └── packages.txt           # system libraries for Streamlit Cloud

## Run locally

    git clone https://github.com/athreyaupadhyaya/interview-coach.git
    cd interview-coach
    python3.13 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Create `.streamlit/secrets.toml` with your own Gemini key (from Google AI Studio):

    GEMINI_API_KEY = "your-key-here"

Then run:

    streamlit run app.py

## Privacy
Videos are processed on the server and **deleted straight after analysis**. Only the **text transcript** is sent to Gemini; no video or audio leaves the app. The API key is stored in Streamlit secrets and is never committed.

## Limitations and future work
- Delivery rules were tuned on a small set of my own recordings and need testing on more speakers, cameras and lighting.
- Run Gemini grading 3 times and take the median to reduce score variation.
- Add live webcam recording in the browser, and track progress across practice sessions.

---
**Author:** Athreya Upadhyaya · B.E. Robotics & AI, Dayananda Sagar College of Engineering · [GitHub](https://github.com/athreyaupadhyaya)
