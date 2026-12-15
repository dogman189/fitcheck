"""Map a 0-1 coordination score to the user-facing 0-10 rating.

Formula pinned by the design doc (global constraint):
    max(0, min(10, int(score * 10 + 0.5)))
"""


def to_rating(score: float) -> int:
    """Round-half-up a [0,1] score to a 0-10 integer, clamped at both ends."""
    return max(0, min(10, int(score * 10 + 0.5)))
