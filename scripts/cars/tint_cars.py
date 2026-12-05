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


def tint(template: Image.Image, colour: str) -> Image.Image:
    pixels = np.array(template).astype(float)
    rgb = pixels[..., :3]
    light = rgb.mean(axis=2, keepdims=True) / 255
    weight = np.clip((light - 0.55) / 0.3, 0, 1)
    base = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)[None, None, :]
    painted = base * np.clip(light * 1.05, 0, 1)
    pixels[..., :3] = rgb * (1 - weight) + painted * weight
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
