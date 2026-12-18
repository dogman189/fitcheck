import numpy as np
from fitcheck_ml.features import extract_features, outfit_features

def _solid(h, w, rgb):
    img = np.zeros((h, w, 3), dtype=np.uint8); img[:, :] = rgb; return img

def test_extract_features_keys_and_ranges():
    f = extract_features(_solid(200, 200, (120, 60, 30)))
    assert set(f) >= {"brightness", "saturation", "contrast", "color_count", "palette"}
    assert 0.0 <= f["brightness"] <= 255.0
    assert 0.0 <= f["saturation"] <= 1.0
    assert 0.0 <= f["contrast"] <= 1.0
    assert isinstance(f["color_count"], int) and f["color_count"] >= 1
    assert isinstance(f["palette"], list)

def test_solid_color_has_low_color_count():
    assert extract_features(_solid(100, 100, (255, 255, 255)))["color_count"] <= 3


def _muted_outfit(seed=7):
    """Three low-saturation garment bands (beige/gray/taupe) + photo noise.

    Visually a cohesive 3-color muted colorway; JPEG noise, lighting and fabric
    texture make individual pixels vary, which is what real uploads look like.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    for lo, hi, base in [(0, 80, (210, 200, 185)),
                         (80, 160, (150, 150, 148)),
                         (160, 240, (190, 180, 170))]:
        band = np.tile(np.array(base, dtype=np.float32), (hi - lo, 200, 1))
        band += rng.normal(0.0, 6.0, band.shape)
        img[lo:hi] = np.clip(band, 0, 255).astype(np.uint8)
    return img


def test_muted_colorway_with_noise_is_not_too_many_colors():
    """color_count must reflect distinct colors a viewer sees, not every bin
    that photo noise happens to occupy.

    Break caught: counting raw occupied quantization bins inflates this to ~26
    for a 3-color muted outfit, so detect_issues wrongly emits too_many_colors
    ("Too many colors are competing") on a cohesive muted colorway.
    """
    assert extract_features(_muted_outfit())["color_count"] <= 5


def test_palette_is_not_always_empty():
    f = extract_features(_solid(200, 200, (120, 60, 30)))
    assert len(f["palette"]) >= 1 and f["palette"][0] == (112, 48, 16)  # bin centers


def test_noisy_multicolor_scene_counts_multiple_colors():
    # uniform random pixels: every quantization bin holds < 1% of pixels
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (120, 120, 3)).astype(np.uint8)
    assert extract_features(img)["color_count"] >= 2
    assert len(extract_features(img)["palette"]) >= 2


def test_distinct_colorful_outfit_still_counts_many_colors():
    """Guard against over-correcting: six clearly distinct saturated colors
    must still read as too many, or too_many_colors never fires again."""
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    for k, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255),
                           (255, 255, 0), (255, 0, 255), (0, 255, 255)]):
        img[k * 40:(k + 1) * 40] = c
    assert extract_features(img)["color_count"] > 5


def test_outfit_features_sees_both_bands():
    top = _solid(100, 200, (200, 50, 50))
    bot = _solid(100, 200, (40, 40, 120))
    f = outfit_features([top, bot])
    assert len(f["palette"]) == 2 and set(f) == set(extract_features(top))


def test_outfit_features_single_band_matches_extract_features():
    img = _solid(100, 100, (120, 60, 30))
    assert outfit_features([img]) == extract_features(img)


def test_outfit_features_empty_bands_does_not_crash():
    f = outfit_features([])
    assert set(f) >= {"brightness", "color_count", "palette"}


def test_outfit_features_accepts_pixel_clouds():
    img = _solid(100, 100, (120, 60, 30))
    assert outfit_features([img.reshape(-1, 3)]) == outfit_features([img])


def test_outfit_features_mixed_crop_and_cloud():
    top = _solid(100, 200, (200, 50, 50))
    bot = _solid(100, 200, (40, 40, 120))
    assert outfit_features([top, bot.reshape(-1, 3)]) == outfit_features([top, bot])


def test_outfit_features_grayscale_band_unchanged():
    gray = np.zeros((100, 100), dtype=np.uint8)
    gray[:, :] = 90
    assert outfit_features([gray]) == extract_features(gray)


def test_lighting_shading_of_one_color_counts_once():
    rng = np.random.default_rng(11)
    img = np.tile(np.array((210, 200, 185), dtype=np.float32), (200, 160, 1))
    img += rng.normal(0.0, 8.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = extract_features(img)
    assert f["color_count"] == 1
    assert len(f["palette"]) == 1


def test_skin_folds_into_the_white_family():
    # white tank + skin arm + light denim: skin is body, not an outfit color,
    # so it folds into the neutral family instead of counting as a fourth color
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:80] = (245, 245, 245)
    img[80:160] = (235, 205, 205)
    img[160:240] = (150, 170, 210)
    assert extract_features(img)["color_count"] == 2


def test_accessory_straps_and_tie_fold_to_one_family():
    # bright yellow suspenders + muted warm tie base are one accessory colorway
    # even though their saturations sit ~0.58 apart (images(4) gate lesson):
    # hue-shifted (>25deg shading window) + saturation-straddling + value-close
    # folds them.
    #
    # Margins of the robust fire (from the ledger, for the next recalibrator):
    # the merge is carried by the suspenders pair — bin hue 50° vs the 60°
    # cap (10° hue margin), satdiff 0.616 vs the 0.45 floor (0.166 saturation
    # margin), valdiff 0 vs the 0.10 cap (0.10 value margin). The tightest
    # observed pair (tie <-> yellow primary bins) carries only 0.009 saturation
    # margin and flipped no rating under the jitter probe.
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:80] = (240, 190, 30)
    img[80:160] = (224, 144, 144)
    img[160:240] = (20, 35, 90)
    assert extract_features(img)["color_count"] == 2


def test_warm_trio_stays_distinct():
    # baguette-photo guard: skin / orange / yellow warm tones are three colors,
    # not one family — the accessory clause's hue floor (>25deg: warm shading
    # is hue-adjacent, accessories are hue-shifted), its saturation gap
    # (>=0.45) and its value window (<=0.10) must leave them alone.
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:60] = (240, 192, 160)
    img[60:120] = (225, 129, 65)
    img[120:180] = (175, 175, 79)
    img[180:240] = (58, 92, 160)
    assert extract_features(img)["color_count"] == 4


def test_white_highlight_folds_into_light_shirt():
    # a light-blue shirt's near-white highlights are the same garment color,
    # not a second palette entry (images(4): white tee highlight vs shirt blue).
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[0:100] = (208, 240, 240)
    img[100:200] = (141, 181, 231)
    assert extract_features(img)["color_count"] == 1


def test_washed_denim_scene_stays_honest():
    # the images(2) shape: white tank, skin arm, washed light denim, dark shoes
    # must read as three colors, not four-plus (the too_many_colors false flag)
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:60] = (240, 240, 240)
    img[60:120] = (235, 205, 205)
    img[120:200] = (160, 180, 215)
    img[200:240] = (50, 50, 55)
    assert extract_features(img)["color_count"] == 3


def test_reds_fold_across_the_hue_seam():
    # Red garments are the most common fashion color and must merge across
    # the 0/360 hue seam: raw bands at hue 358° and 2° quantize to bin
    # centers at 352° and 0° (OpenCV units 176 vs 0) — circular distance
    # 8°, so they fold into one family, while linear distance would read
    # 352° and split the garment into two. The hue-opposite teal band
    # (bin center 180°) stays separate under either reading.
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:80] = (240, 26, 33)       # hue 358° -> bin center (240, 16, 48)
    img[80:160] = (170, 28, 23)     # hue 2°   -> bin center (176, 16, 16)
    img[160:240] = (40, 200, 210)   # hue 184° -> bin center (48, 208, 208) = hue 180°
    assert extract_features(img)["color_count"] == 2
