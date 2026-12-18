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
