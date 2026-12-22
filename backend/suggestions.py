"""Issue detection and the suggestion template bank (deterministic, no LLM).

detect_issues flags problems from photo color features; suggest turns flags
into 2-3 concrete tips. Core rating stays local and offline; an LLM for
wording polish is optional and never a dependency.
"""

from fitcheck_ml.cohesion import _is_vivid, _circular_hue_distance, _hue_deg

ISSUES = ("color_clash", "low_contrast", "too_many_colors", "no_neutral", "vivid_clutter")

_MAX_COLORS = 5          # color_count above this -> too_many_colors
# Dark cohesive outfits are legitimately low-contrast (gate photo images(3):
# 0.28 grayscale std with a muted mono palette); 0.3 flagged them falsely.
_MIN_CONTRAST = 0.25     # contrast below this -> low_contrast
_CLASH_HUE = 100.0       # saturated palette colors this far apart (deg) -> color_clash

_TEMPLATES = {
    "color_clash": (
        "Tone down the color clash — keep at most two saturated colors "
        "and let a neutral carry the rest."
    ),
    "too_many_colors": (
        "Too many colors are competing; consolidate to a core palette "
        "of two or three."
    ),
    "low_contrast": (
        "Add contrast — separate the pieces by brightness "
        "(e.g., a darker bottom against a lighter top)."
    ),
    "no_neutral": (
        "Bold colors with no neutral to anchor them — add white, "
        "black, or denim somewhere."
    ),
    "vivid_clutter": (
        "Three or more bold colors are competing — pick one hero "
        "color and let the rest support it."
    ),
}

_GENERIC_TIP = (
    "When in doubt, pair bold colors with neutrals (white, black, denim)."
)


def detect_issues(features: dict) -> list:
    """Return flagged issues from the fixed set, in canonical order.

    color_clash is a color-theory rule, not a model verdict: two saturated
    palette colors more than _CLASH_HUE degrees apart on the hue wheel. (The
    old mean-pair-score gate was unstable on worn photos — the model's scores
    there track background texture, not garments — so it is gone.)

    no_neutral and vivid_clutter read the same vivid palette list: every
    piece bold with nothing to anchor it, and four or more bold colors
    competing at once. Neither moves the score.
    """
    issues = []
    if features.get("color_count", 0) > _MAX_COLORS:
        issues.append("too_many_colors")
    if features.get("contrast", 1.0) < _MIN_CONTRAST:
        issues.append("low_contrast")
    palette = features.get("palette") or []
    vivid = [rgb for rgb in palette if _is_vivid(rgb)]
    saturated = [_hue_deg(rgb) for rgb in vivid]
    clash = any(
        _circular_hue_distance(saturated[i], saturated[j]) > _CLASH_HUE
        for i in range(len(saturated))
        for j in range(i + 1, len(saturated))
    )
    if clash:
        issues.append("color_clash")
    # Every piece vivid, nothing neutral to anchor the look.
    if len(vivid) >= 2 and len(vivid) == len(palette):
        issues.append("no_neutral")
    # 4+ vivid colors compete; three stay cohesive — the analogous-palette
    # contract (test_analogous_palette_does_not_clash) pins exactly that
    # set, so the floor is four, not three.
    if len(vivid) >= 4:
        issues.append("vivid_clutter")
    return [i for i in ISSUES if i in issues]


def suggest(issues: list) -> list:
    """Map issues to 2-3 non-empty deterministic tips (default when none)."""
    out = [_TEMPLATES[i] for i in issues if i in _TEMPLATES]
    if not out:
        return ["Looks cohesive!"]
    if len(out) < 2:
        out.append(_GENERIC_TIP)
    return out[:3]
