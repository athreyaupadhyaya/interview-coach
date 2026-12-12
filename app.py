"""AI Interview Coach: get a question, upload a video answer, get feedback on content AND delivery.

Run locally:  streamlit run app.py
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from coach import llm, scoring, speech, vision

st.set_page_config(page_title="AI Interview Coach", page_icon="🎤", layout="wide")

ROLES = ["Robotics Engineering Intern", "Machine Learning Engineer Intern",
         "Computer Vision Engineer Intern", "Software Engineer Intern", "Data Analyst Intern"]
MAX_SECONDS = 180


@st.cache_resource(show_spinner="Loading the speech model (first time only, ~30 s)...")
def load_whisper():
    """Loaded once and shared by every run of the app."""
    return speech.load_model()


ss = st.session_state
ss.setdefault("question", None)   # {"text": ..., "key_points": [...]}
ss.setdefault("result", None)     # analysis results for the current video

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Interview setup")
    role = st.selectbox("Role", ROLES + ["Other..."])
    if role == "Other...":
        role = st.text_input("Type the role", "Embedded Systems Engineer Intern")
    topic = st.text_input("Topic (optional)", placeholder="e.g. inverse kinematics, SLAM, CNNs")
    difficulty = st.select_slider("Difficulty", ["Beginner", "Intermediate", "Advanced"],
                                  value="Intermediate")
    st.divider()
    st.markdown("**Recording tips**")
    st.markdown("- Camera at eye level, face well lit\n- Head and shoulders in frame\n"
                "- Answer for 1-2 minutes\n- Look at the lens, not the screen")
    st.divider()
    st.caption("🔒 Privacy: your video is analysed on this server and deleted straight after. "
               "Only the text transcript is sent to Gemini.")

# ---------------------------------------------------------------- header
st.title("🎤 AI Interview Coach")
st.write("Get a question → record your answer → upload it → get feedback on **what** you said "
         "(content) and **how** you said it (eye contact, posture, pace, fillers).")

# ---------------------------------------------------------------- 1. question
st.subheader("1. Your question")
source = st.radio("Question source", ["Generate with AI", "Type my own"], horizontal=True,
                  label_visibility="collapsed")
if source == "Generate with AI":
    if st.button("✨ Generate a question", type="primary"):
        with st.spinner("Asking Gemini for a question..."):
            try:
                q = llm.generate_question(role, topic, difficulty)
                ss.question = {"text": q.question, "key_points": q.key_points}
                ss.result = None
            except Exception as e:
                st.error(f"Couldn't generate a question: {e}")
else:
    own = st.text_area("Type the interview question")
    if st.button("Use this question", type="primary") and own.strip():
        ss.question = {"text": own.strip(), "key_points": []}
        ss.result = None

if not ss.question:
    st.info("Generate or type a question to begin.")
    st.stop()

st.success(f"**{ss.question['text']}**")
if ss.question["key_points"]:
    with st.expander("👀 Peek at the key points (try answering first!)"):
        for p in ss.question["key_points"]:
            st.markdown(f"- {p}")


# ---------------------------------------------------------------- 2. upload & analyse
def analyse(uploaded, question, role):
    """Save the upload to a temp file, run vision + speech + LLM, delete the file."""
    suffix = Path(uploaded.name).suffix.lower() or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.getbuffer())
        path = tmp.name
    try:
        _, _, duration = vision.video_info(path)
        if duration > MAX_SECONDS:
            st.error(f"That video is {duration:.0f} s long. Please keep answers under "
                     f"{MAX_SECONDS // 60} minutes.")
            return None
        whisper = load_whisper()
        status = st.status("Analysing your answer...", expanded=True)
        try:
            with status:
                st.write("👀 Checking eye contact, expression and posture...")
                bar = st.progress(0.0)
                frames = vision.analyse_video(path, progress=bar.progress)
                v = vision.vision_report(frames)

                st.write("👂 Transcribing your speech...")
                words, _ = speech.transcribe(path, whisper)
                transcript = speech.to_text(words)
                if len(words) < 5:
                    raise ValueError("Hardly any speech was detected. Check that the video has sound.")
                s = speech.speech_metrics(words)

                st.write("🧠 Grading your answer with Gemini...")
                fb = llm.evaluate_answer(question["text"], transcript, role, question["key_points"])
            status.update(label="Analysis complete ✅", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Analysis failed", state="error")
            st.error(f"Something went wrong: {e}")
            return None
    finally:
        Path(path).unlink(missing_ok=True)   # never keep the user's video

    d = scoring.delivery_scores(v, s)
    return {"vision": v, "speech": s, "words": words, "frames": frames, "feedback": fb,
            "delivery": d, "overall": scoring.overall_score(fb.overall_score, d["delivery"])}


st.subheader("2. Upload your answer")
video = st.file_uploader("Video of your answer (MP4 / MOV / WEBM, up to 3 minutes)",
                         type=["mp4", "mov", "m4v", "webm"])
if video:
    col_video, _ = st.columns([1, 2])
    col_video.video(video)
    if st.button("🔍 Analyse my answer", type="primary"):
        ss.result = analyse(video, ss.question, role)

# ---------------------------------------------------------------- 3. report card
r = ss.result
if not r:
    st.stop()

fb, v, s, d = r["feedback"], r["vision"], r["speech"], r["delivery"]
st.divider()
st.subheader("3. Your report card")

if v["face_found_pct"] < 50:
    st.warning(f"Your face was only found in {v['face_found_pct']:.0f}% of frames, so the "
               "eye-contact and posture results are less reliable. Check lighting and framing.")

c1, c2, c3 = st.columns(3)
c1.metric("Overall", f"{r['overall']:.1f} / 10")
c2.metric("Content: what you said", f"{fb.overall_score} / 10")
c3.metric("Delivery: how you said it", f"{d['delivery']:.1f} / 10")
st.caption("Scores are approximate. AI content grading can vary by about ±1 point between runs, "
           "and delivery scores come from simple rules. The written feedback matters more than the number.")

tab_content, tab_delivery, tab_transcript = st.tabs(["📝 Content", "🎥 Delivery", "📄 Transcript"])

with tab_content:
    st.markdown(f"**Summary:** {fb.summary}")
    sub = fb.scores.model_dump()
    for col, (name, val) in zip(st.columns(len(sub)), sub.items()):
        col.metric(name.replace("_", " ").title(), f"{val}/10")

    a, b, c = st.columns(3)
    a.markdown("**✅ Strengths**")
    for x in fb.strengths:
        a.markdown(f"- {x}")
    b.markdown("**❓ Missing points**")
    for x in fb.missing_points:
        b.markdown(f"- {x}")
    c.markdown("**🛠️ How to improve**")
    for x in fb.improvements:
        c.markdown(f"- {x}")

    st.markdown("**💡 A stronger answer you could give**")
    st.info(fb.improved_answer)

with tab_delivery:
    m = st.columns(6)
    m[0].metric("Eye contact", f"{v['eye_contact_pct']:.0f}%", help="Target: 70%+")
    m[1].metric("Pace", f"{s['wpm']:.0f} wpm", help="Target: 120-160 words per minute")
    m[2].metric("Fillers", f"{s['fillers_per_min']:.1f}/min", help="Target: 1 per minute or fewer")
    m[3].metric("Long pauses", f"{s['long_pauses']}", help="Silences longer than 2 seconds")
    m[4].metric("Face touching", f"{v['face_touch_pct']:.0f}%", help="Share of frames with a hand near the face")
    m[5].metric("Shoulders level", f"{v['shoulders_level_pct']:.0f}%", help="Target: 90%+")

    st.markdown("**🎯 Coaching tips**")
    for tip in scoring.tips(v, s):
        st.markdown(f"- {tip}")

    st.markdown("**Eye contact over time**")
    st.line_chart(vision.eye_contact_timeline(r["frames"]), height=220)

    st.markdown("**Speech timeline**")
    st.pyplot(speech.plot_timeline(r["words"], "Pace, pauses and fillers"))

    with st.expander("How the delivery score is calculated"):
        rows = [{"part": k.replace("_", " "), "score /10": round(d[k], 1),
                 "weight": f"{int(w * 100)}%"} for k, w in scoring.WEIGHTS.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Slouch is measured but not scored: a front-facing camera can't judge it reliably.")

with tab_transcript:
    st.markdown(speech.highlight_fillers(r["words"]))
    st.caption(f"{s['words']} words in {s['speaking_time']:.0f} s. Fillers are shown in orange. "
               "The transcript is automatic, so small errors are normal.")
