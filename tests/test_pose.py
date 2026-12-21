import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

import fitcheck_ml.mask as mask_mod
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


class _FakeResp:
    """urlopen context manager over a fixed payload.

    read() returns the payload once, then b"" — copyfileobj loops until EOF,
    so a fake that never signals EOF hangs the test forever.
    """

    def __init__(self, payload):
        self._payload = payload
        self._sent = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        if self._sent:
            return b""
        self._sent = True
        return self._payload


def test_download_is_bounded_and_atomic(monkeypatch, tmp_path):
    # a stalled connection must not pin the first /rate forever (timeout),
    # and bytes must land at the final path only whole (no .part left).
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return _FakeResp(b"pose-asset-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    p = tmp_path / "asset.task"
    pose._download(pose.POSE_URL, str(p))
    assert p.read_bytes() == b"pose-asset-bytes"
    assert seen["timeout"] == pose._DOWNLOAD_TIMEOUT
    assert not (tmp_path / "asset.task.part").exists()


def test_interrupted_download_leaves_no_truncated_asset(monkeypatch, tmp_path):
    # an interrupted download must never leave a truncated file at the final
    # path: os.path.exists would call it "cached" forever and silently kill
    # the pose path (review I2).
    class Stalled:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            raise OSError("stalled mid-stream")

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: Stalled())
    p = tmp_path / "asset.task"
    with pytest.raises(OSError):
        pose._download(pose.POSE_URL, str(p))
    assert not p.exists()
    assert not (tmp_path / "asset.task.part").exists()


def test_ensure_asset_cached_skips_network(monkeypatch, tmp_path):
    p = tmp_path / "asset.task"
    p.write_bytes(b"cached")

    def boom(url, timeout=None):
        raise AssertionError("cached asset must not trigger a download")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert pose._ensure_asset(str(p)) == str(p)


def test_ensure_asset_download_failure_raises_asset_error(monkeypatch, tmp_path):
    def offline(*args, **kwargs):
        raise OSError("offline")

    # patch both fetch seams so the test is offline-safe against either
    # implementation (urlopen after the atomicity fix, urlretrieve before)
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(urllib.request, "urlretrieve", offline)
    with pytest.raises(PoseAssetError):
        pose._ensure_asset(str(tmp_path / "models" / "asset.task"))


def test_ensure_asset_explicit_override_never_downloads(monkeypatch, tmp_path):
    # The packaged app points FITCHECK_POSE_PATH at its bundled asset; if
    # that file goes missing (corrupt install) the offline promise must
    # hold: hard error, zero network (final-review Important #1).
    missing = tmp_path / "models" / "missing.task"
    monkeypatch.setenv("FITCHECK_POSE_PATH", str(missing))

    def offline(*args, **kwargs):
        raise AssertionError("an explicit pose path must never trigger a download")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(urllib.request, "urlretrieve", offline)
    with pytest.raises(PoseAssetError):
        pose._ensure_asset(str(missing))


def test_ensure_asset_bare_relative_path(monkeypatch):
    # a bare filename ("asset.task") has no dirname: makedirs("") must not
    # crash the download path (review set-aside #7, hardened).
    monkeypatch.setattr(pose, "_download", lambda url, path: None)
    assert pose._ensure_asset("rel.task") == "rel.task"


def test_band_boxes_match_crop_geometry():
    boxes = pose.band_boxes(_rgb(), _fake_landmarks())
    assert boxes == [(47, 100, 80, 219), (100, 192, 80, 219)]


def _red_blob_photo():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    img[60:160, 100:200] = (200, 40, 40)
    return img


def test_person_masked_bands_drop_background():
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))
    bands = pose.person_masked_bands(_red_blob_photo(), landmarker=lm)
    assert bands is not None and len(bands) == 2
    for b in bands:
        assert b.ndim == 2 and b.shape[1] == 3
        assert np.mean(b == np.array([128, 128, 128])) < 0.1


def test_person_masked_bands_falls_back_when_mask_is_none(monkeypatch):
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))
    monkeypatch.setattr(mask_mod, "person_mask", lambda *a, **k: None)
    got = pose.person_masked_bands(_red_blob_photo(), landmarker=lm)
    want = pose.bands_from_landmarks(_red_blob_photo(), _fake_landmarks())
    assert [b.shape for b in got] == [b.shape for b in want]


def test_person_masked_bands_none_when_a_band_is_empty(monkeypatch):
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))

    def top_only(rgb, landmarks):
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        m[60:100, :] = 1
        return m

    monkeypatch.setattr(mask_mod, "person_mask", top_only)
    assert pose.person_masked_bands(_red_blob_photo(), landmarker=lm) is None


def test_person_masked_bands_no_person_is_none():
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(pose_landmarks=[]))
    assert pose.person_masked_bands(_rgb(), landmarker=lm) is None
