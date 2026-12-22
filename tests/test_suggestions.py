from backend.suggestions import detect_issues, suggest

def test_detect_issues_flags_problem():
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.2,
             "color_count": 6,
             "palette": [(255,0,0),(0,255,0),(255,255,0),(0,0,255),(255,255,255),(0,0,0)]}
    # hue rule: blue-vs-yellow sit 180 deg apart -> clash fires without any
    # pair scores; cc 6 > 5 fires too_many_colors; contrast 0.2 < 0.3 fires low_contrast
    assert set(detect_issues(feats)) & {"color_clash", "too_many_colors"}


def test_analogous_palette_does_not_clash():
    # red/orange/amber are close on the hue wheel; cream is unsaturated
    feats = {"brightness": 120.0, "saturation": 0.6, "contrast": 0.5,
             "color_count": 4,
             "palette": [(255,0,0),(255,128,0),(230,180,90),(235,230,220)]}
    assert detect_issues(feats) == []


def test_dark_muted_palette_flags_nothing():
    # images(3): dark teal + muted khaki are earth tones, not a clash, and a
    # dark cohesive outfit is legitimately low-contrast (0.28 > 0.25 floor).
    # Raw HSV saturation overvalues dark colors; vividness needs a value floor.
    feats = {"brightness": 89.0, "saturation": 0.28, "contrast": 0.28,
             "color_count": 2,
             "palette": [(80,80,80),(80,80,48),(112,112,112),(48,48,48),(16,48,48)]}
    assert detect_issues(feats) == []

def test_suggest_returns_2_to_3_nonempty():
    out = suggest(["color_clash", "low_contrast"])
    assert 2 <= len(out) <= 3 and all(s.strip() for s in out)

def test_suggest_empty_issues_default():
    out = suggest([])
    assert len(out) >= 1 and all(s.strip() for s in out)


def test_no_neutral_fires_on_all_vivid():
    # red/orange are vivid and hue-close (no clash); neither is a neutral.
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.5,
             "color_count": 2,
             "palette": [(255, 0, 0), (255, 128, 0)]}
    assert detect_issues(feats) == ["no_neutral"]


def test_no_neutral_silent_when_a_neutral_exists():
    feats = {"brightness": 120.0, "saturation": 0.6, "contrast": 0.5,
             "color_count": 3,
             "palette": [(255, 0, 0), (255, 128, 0), (235, 230, 220)]}
    assert detect_issues(feats) == []


def test_vivid_clutter_fires_on_four_plus():
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.5,
             "color_count": 4,
             "palette": [(255, 0, 0), (0, 255, 0), (255, 255, 0), (0, 0, 255)]}
    assert "vivid_clutter" in detect_issues(feats)


def test_vivid_clutter_silent_on_three_vivid():
    # the analogous-palette contract: three vivid warm colors is cohesive,
    # not clutter (test_analogous_palette_does_not_clash pins the same set).
    feats = {"brightness": 120.0, "saturation": 0.6, "contrast": 0.5,
             "color_count": 4,
             "palette": [(255, 0, 0), (255, 128, 0), (230, 180, 90), (235, 230, 220)]}
    assert "vivid_clutter" not in detect_issues(feats)


def test_new_flags_stay_silent_on_gate_palette():
    # Review Focus #4: images(3) — the dark muted mono palette of the
    # six-photo gate. No new issue may fire on it.
    feats = {"brightness": 89.0, "saturation": 0.28, "contrast": 0.28,
             "color_count": 2,
             "palette": [(80, 80, 80), (80, 80, 48), (112, 112, 112),
                         (48, 48, 48), (16, 48, 48)]}
    assert detect_issues(feats) == []


def test_suggest_maps_new_issues():
    out = suggest(["no_neutral", "vivid_clutter"])
    assert 2 <= len(out) <= 3 and all(s.strip() for s in out)
    assert out == ["Bold colors with no neutral to anchor them — add white, "
                   "black, or denim somewhere.",
                   "Three or more bold colors are competing — pick one hero "
                   "color and let the rest support it."]
