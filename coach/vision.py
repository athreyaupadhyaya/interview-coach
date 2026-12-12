"""Vision analysis: eye contact, facial expression and posture from an interview video.

One pass over the video runs MediaPipe FaceLandmarker and PoseLandmarker on the same frames.
Thresholds were tuned in notebooks/03_eye_contact.ipynb.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
POSE_MODEL = MODELS_DIR / "pose_landmarker_lite.task"

# --- Thresholds ---
YAW_MAX, PITCH_MAX, BLINK_MAX, LOOK_MAX = 15, 20, 0.5, 0.5   # eye contact
SMILE_T = 0.3                                                 # smile
TILT_MAX = 5                                                  # shoulders level (degrees)
SLOUCH_DROP = 0.85                                            # slouch (info only, not scored)
TOUCH_DIST = 0.6                                              # wrist near nose, x shoulder width

EXPRESSIVE = ["browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft",
              "browDownRight", "mouthSmileLeft", "mouthSmileRight",
              "cheekSquintLeft", "cheekSquintRight"]

NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 11, 12, 15, 16


# ---------------- Video reading ----------------
def video_info(path):
    """Return (fps, frame_count, duration_seconds)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frames, frames / fps


def iter_frames(path, target_fps=5, max_side=640):
    """Yield (time_s, RGB frame) sampled at about target_fps, resized so the long side <= max_side."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / target_fps))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            yield idx / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()


# ---------------- MediaPipe models ----------------
def _make_face():
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return mp_vision.FaceLandmarker.create_from_options(options)


def _make_pose():
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=mp_vision.RunningMode.VIDEO, num_poses=1)
    return mp_vision.PoseLandmarker.create_from_options(options)


def head_angles(matrix):
    """Yaw, pitch, roll in degrees from the 4x4 facial transformation matrix."""
    R = np.array(matrix)[:3, :3]
    R = R / np.linalg.norm(R, axis=0)
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], np.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def _face_row(res):
    if not res.face_landmarks:
        return {"face": False}
    yaw, pitch, roll = head_angles(res.facial_transformation_matrixes[0])
    bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
    row = {"face": True, "yaw": yaw, "pitch": pitch, "roll": roll,
           "blink": (bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2,
           "look_down": (bs["eyeLookDownLeft"] + bs["eyeLookDownRight"]) / 2,
           "look_side": max(bs["eyeLookOutLeft"], bs["eyeLookOutRight"]),
           "smile": (bs["mouthSmileLeft"] + bs["mouthSmileRight"]) / 2}
    row.update({f"bs_{k}": v for k, v in bs.items()})
    return row


def _pose_row(res, w, h):
    if not res.pose_landmarks:
        return {"pose": False}
    lm = res.pose_landmarks[0]

    def px(i):
        return np.array([lm[i].x * w, lm[i].y * h])

    nose, ls, rs = px(NOSE), px(L_SHOULDER), px(R_SHOULDER)
    width = np.linalg.norm(ls - rs)
    if width < 1:
        return {"pose": False}
    mid = (ls + rs) / 2
    tilt = np.degrees(np.arctan2(ls[1] - rs[1], abs(ls[0] - rs[0])))
    touch = any(lm[i].visibility > 0.5 and np.linalg.norm(px(i) - nose) < TOUCH_DIST * width
                for i in (L_WRIST, R_WRIST))
    return {"pose": True, "tilt": tilt, "neck_ratio": (mid[1] - nose[1]) / width,
            "shoulder_w": width, "nose_x": nose[0], "nose_y": nose[1], "face_touch": touch}


# ---------------- Main pass ----------------
def analyse_video(path, target_fps=5, progress=None):
    """Run face + pose on every sampled frame. Returns one row per frame.

    progress: optional function called with a number 0..1 (e.g. a Streamlit progress bar).
    """
    fps, n_frames, _ = video_info(path)
    total = max(1, n_frames // max(1, round(fps / target_fps)))
    rows = []
    with _make_face() as face, _make_pose() as pose:
        for i, (t, frame) in enumerate(iter_frames(path, target_fps)):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            ts = int(t * 1000)
            row = {"t": t}
            row.update(_face_row(face.detect_for_video(img, ts)))
            row.update(_pose_row(pose.detect_for_video(img, ts), frame.shape[1], frame.shape[0]))
            rows.append(row)
            if progress and i % 10 == 0:
                progress(min(1.0, i / total))
    if progress:
        progress(1.0)
    return pd.DataFrame(rows)


# ---------------- Metrics ----------------
def eye_contact_mask(df):
    """True for frames where the speaker is looking at the camera."""
    if "yaw" not in df:
        return pd.Series(False, index=df.index)
    return (df["face"]
            & (df["yaw"].abs() < YAW_MAX) & (df["pitch"].abs() < PITCH_MAX)
            & (df["blink"] < BLINK_MAX) & (df["look_down"] < LOOK_MAX)
            & (df["look_side"] < LOOK_MAX))


def eye_contact_timeline(df, window=15):
    """Rolling eye-contact % (15 frames = 3 s at 5 fps), indexed by time, for a line chart."""
    s = eye_contact_mask(df).astype(float).rolling(window, min_periods=1, center=True).mean() * 100
    return pd.DataFrame({"time (s)": df["t"].round(1), "eye contact %": s}).set_index("time (s)")


def _num(x):
    return float(np.nan_to_num(x))


def expression_metrics(df):
    d = df[df["face"]]
    if d.empty:
        return {"smile_pct": 0.0, "smile_start": 0.0, "smile_end": 0.0, "expressiveness": 0.0}
    end_t = df["t"].max()
    return {
        "smile_pct": _num((d["smile"] > SMILE_T).mean() * 100),
        "smile_start": _num(d.loc[d["t"] <= 5, "smile"].max()),
        "smile_end": _num(d.loc[d["t"] >= end_t - 5, "smile"].max()),
        "expressiveness": _num(d[[f"bs_{n}" for n in EXPRESSIVE]].std().mean() * 100),
    }


def posture_metrics(df):
    d = df[df["pose"]]
    if d.empty:
        return {"shoulders_level_pct": 0.0, "median_tilt": 0.0, "slouch_pct": 0.0,
                "movement": 0.0, "face_touch_pct": 0.0}
    width = d["shoulder_w"].median()
    move = np.hypot(d["nose_x"].diff(), d["nose_y"].diff()) / width
    baseline = d["neck_ratio"].quantile(0.9)
    return {
        "shoulders_level_pct": _num((d["tilt"].abs() < TILT_MAX).mean() * 100),
        "median_tilt": _num(d["tilt"].abs().median()),
        "slouch_pct": _num((d["neck_ratio"] < SLOUCH_DROP * baseline).mean() * 100),
        "movement": _num(move.mean() * 100),
        "face_touch_pct": _num(d["face_touch"].astype(bool).mean() * 100),
    }


def vision_report(df):
    """All vision metrics in one dictionary."""
    return {
        "face_found_pct": _num(df["face"].mean() * 100),
        "eye_contact_pct": _num(eye_contact_mask(df).mean() * 100),
        **expression_metrics(df),
        **posture_metrics(df),
    }
