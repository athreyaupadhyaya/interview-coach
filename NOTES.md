MY AI/ML PROJECTS
=================

PROJECT 1 – AI-Based Predictive Maintenance System ✅
GitHub: github.com/athreyaupadhyaya/predictive-maintenance
Live app: https://predictive-maintenance-athreya.streamlit.app

What it does:
- Predicts machine failures from sensor data (AI4I 2020 dataset)
- Streamlit app: enter sensor readings → get failure risk

Tech stack: Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit

Results:
- Random Forest with decision threshold 0.3
- Caught 57 of 68 failures → Recall 83.8%, Precision 86.4%
- PR-AUC 0.878

Key points for interviews:
- Dataset was imbalanced (few failures) → used recall and PR-AUC, not accuracy
- Lowered the threshold from 0.5 to 0.3 to catch more failures


PROJECT 2 – Intelligent AI Interview Coach ✅
GitHub: github.com/athreyaupadhyaya/interview-coach
Live app: https://interview-coach-athreya.streamlit.app

What it does:
- Upload a video answer → feedback on WHAT you said (content)
  and HOW you said it (eye contact, posture, pace, fillers, pauses)

Tech stack: OpenCV, MediaPipe, faster-whisper, Google Gemini,
Pydantic, Pandas, Matplotlib, Streamlit

How it works:
- Vision: MediaPipe face + pose landmarks → eye contact, smile,
  shoulder tilt, face touching
- Speech: Whisper transcription with word timestamps → pace (wpm),
  fillers per minute, pauses
- Content: Gemini grades the transcript with a rubric
  (structured JSON output)
- Overall score = 50% content + 50% delivery

Results (same answer recorded 3 ways):
- Good: delivery 9.8, content 5, overall 7.4
- Nervous: delivery 5.4, content 6, overall 5.7
- Distracted: delivery 4.8, content 5, overall 4.9

Key finding:
- Best delivery ≠ best content → that's why the app measures both

Key points for interviews:
- Eye gaze (blendshapes) mattered more than head pose for eye contact
- Slouch is measured but not scored (a front camera can't judge it)
- Whisper removes fillers by default → used a filler prompt to keep them
- LLM scores vary ±1 → labelled approximate, retry + fallback on API errors
- Privacy: videos deleted after analysis, only text sent to Gemini,
  API key kept in secrets

Deployment fixes I solved:
- OpenCV needed the full version number (5.1.0.95)
- Added Linux libraries (libgl1, libegl1, libgles2) in packages.txt


PROJECT 3 – AI-Powered Personal Finance → not started
PROJECT 4 – AI-Based Autonomous Mobile Robot → not started
