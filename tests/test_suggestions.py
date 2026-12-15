from backend.suggestions import detect_issues, suggest

def test_detect_issues_flags_problem():
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.2,
             "color_count": 6,
             "palette": [(255,0,0),(0,255,0),(255,255,0),(0,0,255),(255,255,255),(0,0,0)]}
    assert set(detect_issues(feats, [0.3])) & {"color_clash", "too_many_colors"}

def test_suggest_returns_2_to_3_nonempty():
    out = suggest(["color_clash", "low_contrast"])
    assert 2 <= len(out) <= 3 and all(s.strip() for s in out)

def test_suggest_empty_issues_default():
    out = suggest([])
    assert len(out) >= 1 and all(s.strip() for s in out)
