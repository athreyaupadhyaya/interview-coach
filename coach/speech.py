"""Speech analysis: transcription with faster-whisper, then pace, fillers and pauses.

Thresholds were tuned in notebooks/04_speech.ipynb.
"""
import av
from matplotlib.figure import Figure  # no pyplot: safe inside Streamlit and on servers
import numpy as np
import pandas as pd

SAMPLE_RATE = 16000
FILLER_PROMPT = "Umm, so, uh, I think, like, you know, the answer is, hmm, basically this."
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "hmm", "like"}
FILLER_PHRASES = {"you know", "i mean", "sort of", "kind of"}
PAUSE_T, LONG_PAUSE_T = 1.0, 2.0
TARGET_WPM = (120, 160)


def load_model(size="small.en"):
    """Load Whisper once (slow). In the app this is cached with st.cache_resource."""
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def load_audio(path, sr=SAMPLE_RATE):
    """Decode the audio track to a mono float32 array at 16 kHz using PyAV."""
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("This video has no audio track.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray())
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray())
    audio = np.concatenate(chunks, axis=1).flatten()
    return audio.astype(np.float32) / 32768.0


def transcribe(path, model):
    """Return (words DataFrame [word, start, end, prob], audio duration in s)."""
    audio = load_audio(path)
    segments, _ = model.transcribe(audio, language="en", word_timestamps=True,
                                   initial_prompt=FILLER_PROMPT)
    rows = [{"word": w.word.strip(), "start": w.start, "end": w.end, "prob": w.probability}
            for seg in segments for w in (seg.words or [])]
    words = pd.DataFrame(rows, columns=["word", "start", "end", "prob"])
    return words, len(audio) / SAMPLE_RATE


def to_text(words):
    return " ".join(words["word"]).strip()


def filler_mask(words):
    """True for each word that is a filler (or part of a filler phrase)."""
    clean = words["word"].str.lower().str.replace(r"[^\w']", "", regex=True)
    single = clean.isin(FILLERS)
    pair_start = (clean + " " + clean.shift(-1)).isin(FILLER_PHRASES)
    return single | pair_start | pair_start.shift(1, fill_value=False)


def speech_metrics(words):
    n = len(words)
    if n < 2:
        return {"words": n, "speaking_time": 0.0, "wpm": 0.0, "fillers": 0,
                "fillers_per_min": 0.0, "pauses": 0, "long_pauses": 0,
                "longest_pause": 0.0, "pause_pct": 0.0, "clarity": 0.0}
    clean = words["word"].str.lower().str.replace(r"[^\w']", "", regex=True)
    fillers = int(clean.isin(FILLERS).sum()
                  + (clean + " " + clean.shift(-1)).isin(FILLER_PHRASES).sum())
    speaking = words["end"].iloc[-1] - words["start"].iloc[0]
    minutes = max(speaking, 1e-6) / 60
    gaps = (words["start"].shift(-1) - words["end"]).dropna()
    pauses = gaps[gaps > PAUSE_T]
    return {
        "words": n,
        "speaking_time": float(speaking),
        "wpm": float(n / minutes),
        "fillers": fillers,
        "fillers_per_min": float(fillers / minutes),
        "pauses": int(len(pauses)),
        "long_pauses": int((gaps > LONG_PAUSE_T).sum()),
        "longest_pause": float(gaps.max()) if len(gaps) else 0.0,
        "pause_pct": float(pauses.sum() / speaking * 100) if speaking else 0.0,
        "clarity": float(words["prob"].mean() * 100),
    }


def plot_timeline(words, title="Speech timeline"):
    """Rolling 10-s pace, target band, pauses (red) and fillers (x). Returns a matplotlib figure."""
    fig = Figure(figsize=(10, 3.2))
    ax = fig.subplots()
    if len(words) < 2:
        ax.set_title("Not enough speech to plot")
        return fig
    end = words["end"].max()
    ts = np.arange(3, end + 0.5, 0.5)
    starts = words["start"].to_numpy()
    window = np.minimum(ts, 10)
    rate = [((starts > t - w) & (starts <= t)).sum() / w * 60 for t, w in zip(ts, window)]
    ax.plot(ts, rate, lw=2, label="pace (words/min, 10-s window)")
    ax.axhspan(*TARGET_WPM, color="green", alpha=0.12, label=f"target {TARGET_WPM[0]}–{TARGET_WPM[1]} wpm")

    gaps = words["start"].shift(-1) - words["end"]
    for e, g in zip(words["end"], gaps):
        if g > PAUSE_T:
            ax.axvspan(e, e + g, color="red", alpha=0.25)
    f = words[filler_mask(words)]
    ax.scatter(f["start"], np.full(len(f), 15), marker="x", color="black", label="filler", zorder=3)

    ax.plot([], [], color="red", alpha=0.25, lw=8, label=f"pause > {PAUSE_T:.0f} s")
    ax.set(xlabel="time (s)", ylabel="words / min", title=title, xlim=(0, end), ylim=(0, max(220, max(rate) + 20)))
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def highlight_fillers(words):
    """Transcript as Markdown with fillers in bold orange (Streamlit colour syntax)."""
    mask = filler_mask(words)
    return " ".join(f":orange[**{w}**]" if m else w for w, m in zip(words["word"], mask))
