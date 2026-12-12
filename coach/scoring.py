"""Turn raw delivery metrics into 0-10 scores and plain-English coaching tips.

These are simple, transparent rules (not AI), so the scores are approximate.
Slouch is NOT scored: a front-facing camera can't see it reliably (see notebook 03).
"""
import numpy as np

WEIGHTS = {"eye_contact": 0.30, "pace": 0.20, "fillers": 0.20, "pauses": 0.15, "composure": 0.15}
PACE_LOW, PACE_HIGH = 120, 160
SMILE_T = 0.3


def _clip(x):
    return float(np.clip(x, 0, 10))


def delivery_scores(v, s):
    """v = vision_report(...), s = speech_metrics(...). Returns sub-scores and 'delivery'."""
    wpm = s["wpm"]
    if wpm < PACE_LOW:
        pace = 10 - (PACE_LOW - wpm) / 8          # lose 1 point per 8 wpm outside the band
    elif wpm > PACE_HIGH:
        pace = 10 - (wpm - PACE_HIGH) / 8
    else:
        pace = 10
    scores = {
        "eye_contact": _clip(v["eye_contact_pct"] / 9),                        # 90% -> 10
        "pace": _clip(pace),
        "fillers": _clip(10 - max(0, s["fillers_per_min"] - 1)),               # <=1/min is fine
        "pauses": _clip(10 - max(0, s["pause_pct"] - 5) * 0.5),                # <=5% silence is fine
        "composure": _clip(10 - v["face_touch_pct"] / 2 - max(0, v["movement"] - 1.5) * 2),
    }
    scores["delivery"] = sum(scores[k] * w for k, w in WEIGHTS.items())
    return scores


def overall_score(content, delivery):
    """Half what you said, half how you said it."""
    return round(0.5 * content + 0.5 * delivery, 1)


def tips(v, s):
    out = []
    if v["eye_contact_pct"] < 70:
        out.append(f"**Eye contact ({v['eye_contact_pct']:.0f}%)**: look at the camera lens, not at the "
                   "screen. The lens is the interviewer's eyes. Aim for 70%+.")
    if v["smile_pct"] < 5 and max(v["smile_start"], v["smile_end"]) < SMILE_T:
        out.append("**Smile**: you didn't smile. A short smile when you start and finish makes you "
                   "come across as confident and friendly.")
    if s["wpm"] > PACE_HIGH:
        out.append(f"**Pace ({s['wpm']:.0f} wpm)**: a little fast. Pause for a breath between key points.")
    elif 0 < s["wpm"] < PACE_LOW:
        out.append(f"**Pace ({s['wpm']:.0f} wpm)**: slow. Rehearse the main points so they flow; "
                   f"aim for {PACE_LOW}-{PACE_HIGH} wpm.")
    if s["fillers_per_min"] > 3:
        out.append(f"**Fillers ({s['fillers_per_min']:.1f}/min)**: swap 'um', 'uh' and 'like' for a "
                   "silent pause. Silence sounds more confident than fillers.")
    if s["long_pauses"] > 0:
        out.append(f"**Long pauses ({s['long_pauses']} over 2 s, longest {s['longest_pause']:.1f} s)**: "
                   "if you need time, say \"Let me think about that for a second.\"")
    if v["face_touch_pct"] > 5:
        out.append(f"**Hands near face ({v['face_touch_pct']:.0f}% of frames)**: rest your hands on the "
                   "desk or your lap. Touching your face reads as nervousness.")
    if v["movement"] > 2:
        out.append("**Movement**: you shifted around a lot. Sit back and keep your head steady.")
    if v["shoulders_level_pct"] < 90:
        out.append("**Posture**: your shoulders were tilted often. Sit up straight and square to the camera.")
    if not out:
        out.append("**Great delivery!** Nothing major to fix. Focus on the content feedback.")
    return out
