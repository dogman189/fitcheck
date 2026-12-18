import numpy as np
import pytest
import cv2

import fitcheck_ml.mask as mask_mod


def _photo(h=200, w=300):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)          # uniform background
    img[60:160, 100:200] = (200, 40, 40)  # person: saturated red blob
    return img


def _landmarks():
    # x must vary: a zero-width landmark span makes the GrabCut rectangle
    # degenerate (width 0), which is not what these tests are about.
    lms = [(0.5, 0.5)] * 33
    lms[11] = lms[12] = (0.5, 0.30)
    lms[23] = lms[24] = (0.5, 0.50)
    lms[27] = lms[28] = (0.5, 0.90)
    for i in range(33):
        lms[i] = (0.35 + 0.3 * (i % 7) / 6, lms[i][1])
    return lms


def test_mask_covers_person_not_background():
    m = mask_mod.person_mask(_photo(), _landmarks())
    assert m is not None and m.dtype == np.uint8
    assert m[100, 150] == 1
    assert m[10, 10] == 0


def test_mask_degenerate_uniform_image_is_none():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    assert mask_mod.person_mask(img, _landmarks()) is None


def test_mask_grabcut_failure_is_none(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("grabcut down")
    monkeypatch.setattr(cv2, "grabCut", boom)
    assert mask_mod.person_mask(_photo(), _landmarks()) is None


def test_mask_person_touching_edge():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    img[60:160, 0:80] = (200, 40, 40)
    lms = [(0.1, 0.5)] * 33
    lms[11] = lms[12] = (0.05, 0.30)
    lms[23] = lms[24] = (0.25, 0.50)
    lms[27] = lms[28] = (0.05, 0.90)
    m = mask_mod.person_mask(img, lms)
    assert m is not None and m[100, 40] == 1


def _large_photo():
    # A routine phone photo shape (2000x3000), same content geometry as
    # _photo(): uniform grey background, saturated red person blob.
    img = np.zeros((2000, 3000, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    img[600:1600, 1000:2000] = (200, 40, 40)
    return img


def test_mask_resolution_matches_large_input():
    # GrabCut runs on a downscaled copy of big photos, but the mask comes
    # back at input resolution: pose.person_masked_bands intersects it with
    # full-resolution band crops, so the shapes must agree.
    img = _large_photo()
    m = mask_mod.person_mask(img, _landmarks())
    assert m is not None
    assert m.shape == img.shape[:2]


def test_mask_is_byte_identical_for_repeated_large_input():
    # Determinism pin: rect init + fixed interpolation, no randomness — the
    # same input must give a byte-identical mask every time.
    img = _large_photo()
    m1 = mask_mod.person_mask(img, _landmarks())
    m2 = mask_mod.person_mask(img, _landmarks())
    assert m1 is not None and m2 is not None
    assert m1.tobytes() == m2.tobytes()
