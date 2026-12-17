from types import SimpleNamespace

import numpy as np
import pytest

import fitcheck_ml.pose as pose
from fitcheck_ml.pose import PoseAssetError, bands_from_landmarks, person_bands, pose_asset_path


def _rgb(h=200, w=300):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _fake_landmarks():
    """33 normalized (x, y) points: shoulders y=.3, hips y=.5, ankles y=.9,
    x spread across 0.3..0.7 so the column span is 90..210 on a 300px width."""
    lms = [(0.5, 0.5)] * 33
    lms[11] = lms[12] = (0.5, 0.30)
    lms[23] = lms[24] = (0.5, 0.50)
    lms[27] = lms[28] = (0.5, 0.90)
    for i in range(33):
        lms[i] = (0.3 + 0.4 * (i % 7) / 6, lms[i][1])
    return lms


def test_bands_from_landmarks_geometry():
    # h=200, w=300: shoulder=60, hip=100, ankle=180; x span 90..210, pad 9.68
    bands = bands_from_landmarks(_rgb(), _fake_landmarks())
    assert bands is not None and len(bands) == 2
    top, bot = bands
    assert top.shape == (53, 139, 3)  # rows int(60-12.1)=47 : 100, cols 80:219
    assert bot.shape == (92, 139, 3)  # rows 100 : int(180+12.1)=192


def test_degenerate_landmarks_return_none():
    assert bands_from_landmarks(_rgb(), [(0.5, 0.5)] * 33) is None


def _fake_mediapipe_lms():
    """Same pose as _fake_landmarks, but .x/.y objects like the real ones —
    person_bands converts those to tuples for bands_from_landmarks."""
    return [SimpleNamespace(x=p[0], y=p[1]) for p in _fake_landmarks()]


def test_person_bands_with_injected_landmarker():
    lm = SimpleNamespace(detect=lambda img: SimpleNamespace(pose_landmarks=[_fake_mediapipe_lms()]))
    bands = person_bands(_rgb(), landmarker=lm)
    assert bands is not None and len(bands) == 2


def test_person_bands_no_person_detected():
    lm = SimpleNamespace(detect=lambda img: SimpleNamespace(pose_landmarks=[]))
    assert person_bands(_rgb(), landmarker=lm) is None


def test_person_bands_fails_safe_without_asset(monkeypatch):
    # no network in tests: the fetch seam itself is the failure
    def boom(path):
        raise PoseAssetError("pose asset unavailable")

    monkeypatch.setattr(pose, "_ensure_asset", boom)
    assert person_bands(_rgb()) is None


def test_pose_asset_path_env_override(monkeypatch, tmp_path):
    p = tmp_path / "pose.task"
    monkeypatch.setenv("FITCHECK_POSE_PATH", str(p))
    assert pose_asset_path() == str(p)


def test_landmarker_uses_lenient_detection_confidence():
    # mediapipe's 0.5 default flips borderline detections under +-3% crop
    # jitter (measured on the six-photo gate: 4/6 jittered crops undetected,
    # bimodal ratings 2 vs 10); 0.25 detects every gate crop. Degenerate
    # geometry is still rejected downstream by bands_from_landmarks.
    # Options construction is offline: no model load, no network.
    opts = pose._build_options("fake.task")
    assert opts.min_pose_detection_confidence == 0.25
    assert opts.min_pose_presence_confidence == 0.25
