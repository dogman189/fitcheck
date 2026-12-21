"""One-shot icon generator for the Fitcheck release (electron/build/icon.png).

A modest, swappable mark: dark rounded square, warm accent disc, white check.
Run from the repo root:  .venv/bin/python packaging/make_icon.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "electron" / "build" / "icon.png"
S = 512

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# Dark rounded square.
d.rounded_rectangle([8, 8, S - 8, S - 8], radius=96, fill=(30, 30, 38, 255))
# Warm accent disc.
d.ellipse([112, 112, S - 112, S - 112], fill=(233, 150, 82, 255))
# White check, joined curve so the elbow isn't notched.
d.line(
    [(180, 268), (240, 330), (348, 196)],
    fill=(255, 255, 255, 255),
    width=36,
    joint="curve",
)

OUT.parent.mkdir(parents=True, exist_ok=True)
img.save(OUT)
print(f"icon: {OUT}")
