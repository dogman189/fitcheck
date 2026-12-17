import numpy as np
from fitcheck_ml.bands import strip_border_bars, garment_bands
from fitcheck_ml.perception import segment_garments


def _solid(h, w, rgb):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = rgb
    return img


def _watermarked():
    """300x400: 90-row solid black watermark bar, then two garment bands."""
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[0:90, :, :] = (10, 10, 10)
    img[90:200, :, :] = (200, 50, 50)
    img[200:300, :, :] = (40, 40, 120)
    return img


def test_strip_removes_watermark_bar():
    out = strip_border_bars(_watermarked())
    assert out.shape[0] == 210  # rows 90..300 survive


def test_strip_keeps_dark_textured_band():
    rng = np.random.default_rng(5)
    img = _solid(300, 200, (200, 50, 50))
    # sigma 45 per channel: RGB->gray mixes the channels (gray sigma ~ 0.67x),
    # so the band must be textured well past _STRIP_STD_MAX in gray terms.
    img[240:300, :, :] = np.clip(
        np.tile(np.array([15, 15, 15], dtype=np.float32), (60, 200, 1))
        + rng.normal(0.0, 45.0, (60, 200, 3)), 0, 255).astype(np.uint8)
    assert strip_border_bars(img).shape[0] == 300  # textured "dark denim" is not a bar


def test_pose_provider_bands_win():
    top = _solid(50, 80, (200, 50, 50))
    bot = _solid(50, 80, (40, 40, 120))
    bands = garment_bands(_watermarked(), pose_provider=lambda im: [top, bot])
    assert bands[0] is top and bands[1] is bot


def test_provider_none_falls_back_to_segmentation():
    img = _watermarked()
    bands = garment_bands(img, pose_provider=lambda im: None)
    assert len(bands) == len(segment_garments(strip_border_bars(img))) >= 1


def test_provider_raising_falls_back_without_crash():
    img = _watermarked()

    def boom(im):
        raise RuntimeError("pose model exploded")

    bands = garment_bands(img, pose_provider=boom)
    assert len(bands) >= 1


def test_blank_image_still_yields_a_region():  # Review Focus #2 preserved
    assert len(garment_bands(np.zeros((200, 200, 3), dtype=np.uint8))) >= 1
