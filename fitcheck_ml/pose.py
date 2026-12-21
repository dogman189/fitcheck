"""Mediapipe pose-landmark garment bands, wired offline-safe.

Shoulder/hip/ankle landmarks locate the two garment bands directly — no
color-jump guessing, which street photos defeat (garment transitions can be
smooth as a background edge). The pose model asset is cached on first use
(download once, like the keras backbone); every failure mode — missing
asset, failed download, import error, no person, degenerate geometry —
degrades to None and bands.garment_bands falls back to border-bar stripping
+ color-jump segmentation. Tests inject fakes; nothing here runs in CI.
"""

import os
import shutil
import urllib.request

import numpy as np

from . import mask

POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_ASSET = os.path.join(_REPO_ROOT, "models", "pose_landmarker_lite.task")

# Module-level cache: the landmarker is created once per process (the model
# asset itself is cached on disk; this avoids re-creating it per request).
_LANDMARKER = None

# mediapipe defaults both pose confidences to 0.5, which flips borderline
# detections under small framing changes: on the six-photo gate, +-3% crops
# left 4/6 undetected at 0.5 (bimodal ratings), while 0.25 detects every one.
# Degenerate/implausible geometry is still rejected by bands_from_landmarks.
_MIN_CONF = 0.25


class PoseAssetError(Exception):
    """The pose model asset is missing and could not be fetched."""


def pose_asset_path() -> str:
    """Where the pose model asset lives; FITCHECK_POSE_PATH overrides."""
    return os.environ.get("FITCHECK_POSE_PATH", _DEFAULT_ASSET)


_DOWNLOAD_TIMEOUT = 30.0  # a stalled connection must not pin the first /rate forever

def _download(url: str, path: str) -> None:
    """Fetch `url` into `path` atomically, bounded by a timeout.

    Bytes land in `path + '.part'` and are renamed only when complete: an
    interrupted download must never leave a truncated file at the final path
    (os.path.exists would call it "cached" forever, silently killing the
    pose path — review I2).
    """
    part = path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        os.replace(part, path)
    except Exception:
        if os.path.exists(part):
            os.unlink(part)
        raise


def _ensure_asset(path: str) -> str:
    """Return the asset path, downloading it once if missing.

    An explicit FITCHECK_POSE_PATH is an operator-declared location: a file
    missing there is a hard error, never a download. The packaged app sets
    this env var to its bundled asset, and its offline promise must hold even
    when that bundle is corrupted — a silent re-fetch would put the only
    runtime network path back and stall the first /rate for the timeout.
    """
    if os.path.exists(path):
        return path
    if os.environ.get("FITCHECK_POSE_PATH"):
        raise PoseAssetError(
            f"pose asset unavailable: {path} is missing and "
            "FITCHECK_POSE_PATH is set explicitly; refusing to download"
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        _download(POSE_URL, path)
    except Exception as exc:  # offline, DNS, 404, timeout — all degrade the same way
        raise PoseAssetError(f"pose asset unavailable: {exc}") from exc
    return path


def _build_options(asset: str):
    """PoseLandmarkerOptions for `asset` (testable seam: no model load)."""
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options

    return vision.PoseLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=asset),
        num_poses=1,
        min_pose_detection_confidence=_MIN_CONF,
        min_pose_presence_confidence=_MIN_CONF,
    )


def _get_landmarker():
    """Create (and cache) the mediapipe PoseLandmarker; raise on any failure.

    The mediapipe import is lazy so module import stays cheap — the failure
    surfaces here, where _detect catches it and degrades to None — not at
    import.
    """
    global _LANDMARKER
    if _LANDMARKER is None:
        asset = _ensure_asset(pose_asset_path())
        from mediapipe.tasks.python import vision

        _LANDMARKER = vision.PoseLandmarker.create_from_options(_build_options(asset))
    return _LANDMARKER


def band_boxes(rgb: np.ndarray, landmarks) -> list | None:
    """Pure geometry: normalized (x, y) landmarks -> [(y0, y1, x0, x1)] per band.

    top = shoulders (padded up for hat/hair, which landmarks miss) to hips;
    bottom = hips to ankles. Columns span all landmarks plus 8% padding.
    Degenerate geometry (bands shorter than 8 rows) -> None.
    """
    h, w = rgb.shape[:2]
    ys = np.array([p[1] for p in landmarks]) * h
    xs = np.array([p[0] for p in landmarks]) * w
    shoulder = (ys[11] + ys[12]) / 2
    hip = (ys[23] + ys[24]) / 2
    ankle = (ys[27] + ys[28]) / 2
    pad_x = 0.08 * (xs.max() - xs.min() + 1)
    x0 = int(max(0, xs.min() - pad_x))
    x1 = int(min(w, xs.max() + pad_x))
    top_pad = 0.10 * (ankle - shoulder + 1)
    y_top = int(max(0, shoulder - top_pad))
    y_bot = int(min(h, ankle + top_pad))
    if int(hip) - y_top < 8 or y_bot - int(hip) < 8:
        return None
    return [(y_top, int(hip), x0, x1), (int(hip), y_bot, x0, x1)]


def bands_from_landmarks(rgb: np.ndarray, landmarks) -> list | None:
    """Pure geometry: normalized (x, y) landmarks -> [top_band, bottom_band].

    Crops of `band_boxes`; identical output to the pre-mask pipeline, which
    the masked path falls back to when the person mask is degenerate.
    """
    boxes = band_boxes(rgb, landmarks)
    if boxes is None:
        return None
    return [rgb[y0:y1, x0:x1] for (y0, y1, x0, x1) in boxes]


def _detect(rgb: np.ndarray, landmarker=None) -> list | None:
    """Pose landmarks as (x, y) tuples, or None on ANY failure (offline-safe).

    An injected landmarker receives the raw RGB array (test seam); the real
    path wraps it in mp.Image and creates the cached landmarker on first
    use. No exception ever escapes: callers rely on this to fall back cleanly.
    """
    try:
        if landmarker is None:
            landmarker = _get_landmarker()
            import mediapipe as mp

            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        else:
            image = rgb
        res = landmarker.detect(image)
        lms = res.pose_landmarks
        if not lms:
            return None
        return [(lm.x, lm.y) for lm in lms[0]]
    except Exception:
        return None


def person_bands(rgb: np.ndarray, landmarker=None) -> list | None:
    """Pose-located garment-band crops, or None on ANY failure (offline-safe).

    Unmasked column-span crops: the fallback when masking is unavailable.
    """
    lms = _detect(rgb, landmarker)
    if lms is None:
        return None
    try:
        return bands_from_landmarks(rgb, lms)
    except Exception:
        return None


def person_masked_bands(rgb: np.ndarray, landmarker=None) -> list | None:
    """Masked garment bands: per-band pixel clouds of the person only.

    GrabCut carves the person out of the column span so wall/chair/brick
    pixels never enter the color features. A degenerate mask falls back to
    the plain crops; a band with < 8 masked pixels (or any failure) returns
    None so bands.garment_bands falls through to strip+segment. Never raises.
    """
    try:
        lms = _detect(rgb, landmarker)
        if lms is None:
            return None
        boxes = band_boxes(rgb, lms)
        if boxes is None:
            return None
        m = mask.person_mask(rgb, lms)
        if m is None:
            return [rgb[y0:y1, x0:x1] for (y0, y1, x0, x1) in boxes]
        clouds = []
        for (y0, y1, x0, x1) in boxes:
            band = rgb[y0:y1, x0:x1]
            cloud = band[m[y0:y1, x0:x1] == 1]
            if cloud.shape[0] < 8:
                return None
            clouds.append(cloud)
        return clouds
    except Exception:
        return None
