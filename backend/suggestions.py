"""Issue detection and the suggestion template bank (deterministic, no LLM).

detect_issues flags problems from photo features + pairwise compatibility
scores; suggest turns flags into 2-3 concrete tips. Core rating stays local
and offline; an LLM for wording polish is optional and never a dependency.
"""

ISSUES = ("color_clash", "low_contrast", "too_many_colors")

_MAX_COLORS = 5          # color_count above this -> too_many_colors
_MIN_CONTRAST = 0.3      # contrast below this -> low_contrast
_CLASH_MEAN_SCORE = 0.5  # mean pair score below this (with >=2 colors) -> color_clash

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
}

_GENERIC_TIP = (
    "When in doubt, pair bold colors with neutrals (white, black, denim)."
)


def detect_issues(features: dict, pair_scores: list) -> list:
    """Return flagged issues from the fixed set, in canonical order."""
    issues = []
    if features.get("color_count", 0) > _MAX_COLORS:
        issues.append("too_many_colors")
    if features.get("contrast", 1.0) < _MIN_CONTRAST:
        issues.append("low_contrast")
    if pair_scores and features.get("color_count", 0) >= 2:
        mean = sum(pair_scores) / len(pair_scores)
        if mean < _CLASH_MEAN_SCORE:
            issues.append("color_clash")
    return [i for i in ISSUES if i in issues]


def suggest(issues: list) -> list:
    """Map issues to 2-3 non-empty deterministic tips (default when none)."""
    out = [_TEMPLATES[i] for i in issues if i in _TEMPLATES]
    if not out:
        return ["Looks cohesive!"]
    if len(out) < 2:
        out.append(_GENERIC_TIP)
    return out[:3]
