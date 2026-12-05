"""Tint the white car template once per team and write site/img/cars/<team>.webp.

    python scripts/cars/tint_cars.py

The team colours are read from the TEAMS table in site/js/app.js, so they are
defined in one place only.
"""

import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("car-template.png")
OUT = ROOT / "site" / "img" / "cars"
WIDTH = 640
DEFAULT = "#8a8aa0"


def team_colours() -> dict[str, str]:
    source = (ROOT / "site" / "js" / "app.js").read_text(encoding="utf-8")
    table = source.split("const TEAMS = {", 1)[1].split("};", 1)[0]
    return {m[0]: m[1] for m in re.findall(r"(\w+): \['[^']*', '(#[0-9a-fA-F]{6})'\]", table)}


# Boxes (as fractions of the template) around the four tyres, which stay black.
TYRE_BOXES = [(0.10, 0.23, 0.0, 0.23), (0.10, 0.23, 0.77, 1.0), (0.75, 0.875, 0.0, 0.23), (0.75, 0.875, 0.77, 1.0)]


def tyre_mask(height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for x0, x1, y0, y1 in TYRE_BOXES:
        mask[int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)] = True
    return mask


def tint(template: Image.Image, colour: str) -> Image.Image:
    """Paint the light bodywork in `colour`, keeping its shading; tyres and carbon stay as they are."""
    pixels = np.array(template).astype(float)
    rgb = pixels[..., :3]
    light = rgb.mean(axis=2, keepdims=True) / 255
    weight = np.clip((light - 0.30) / 0.18, 0, 1) * (~tyre_mask(*pixels.shape[:2]))[..., None]
    base = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)[None, None, :]
    painted = base * (light / 0.85)
    pixels[..., :3] = np.clip(rgb * (1 - weight) + painted * weight, 0, 255)
    return Image.fromarray(pixels.astype(np.uint8), "RGBA")


def main() -> None:
    template = Image.open(TEMPLATE).convert("RGBA")
    height = round(template.height * WIDTH / template.width)
    OUT.mkdir(parents=True, exist_ok=True)
    colours = team_colours()
    colours["default"] = DEFAULT
    for name, colour in colours.items():
        image = tint(template, colour).resize((WIDTH, height), Image.LANCZOS)
        image.save(OUT / f"{name}.webp", quality=88, method=6)
    print(f"wrote {len(colours)} cars to {OUT}")


if __name__ == "__main__":
    main()
