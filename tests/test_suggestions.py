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
