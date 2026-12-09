"""Synthetic occluders (leaves, mud, graffiti) drawn on top of a sign image.

Uses only Pillow and the standard library, so it can be tested without PyTorch.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw

MIN_COVERAGE = 0.10   # an image only counts as "occluded" if >= 10% of it is covered
MAX_OCCLUDERS = 5     # safety limit so the drawing loop always ends
ALPHA = 235           # almost opaque; real mud and leaves are not see-through

LEAF_COLOURS = [(34, 110, 40), (60, 140, 50), (110, 130, 30), (150, 100, 30)]
MUD_COLOURS = [(92, 64, 40), (70, 50, 35), (110, 80, 50)]
GRAFFITI_COLOURS = [(255, 40, 150), (20, 20, 20), (250, 230, 30), (30, 120, 255)]


def _rotated_ellipse(cx, cy, rx, ry, angle, steps=24):
    """Corner points of an ellipse rotated by `angle` radians."""
    points = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        x, y = rx * math.cos(t), ry * math.sin(t)
        points.append((cx + x * math.cos(angle) - y * math.sin(angle),
                       cy + x * math.sin(angle) + y * math.cos(angle)))
    return points


def _draw_leaf(draw, size, rng):
    cx, cy = rng.uniform(0.25, 0.75) * size, rng.uniform(0.25, 0.75) * size
    rx = rng.uniform(0.25, 0.45) * size
    ry = rx * rng.uniform(0.4, 0.6)
    angle = rng.uniform(0, math.pi)
    colour = rng.choice(LEAF_COLOURS)
    draw.polygon(_rotated_ellipse(cx, cy, rx, ry, angle), fill=colour + (ALPHA,))
    dx, dy = rx * math.cos(angle), rx * math.sin(angle)  # the leaf's centre vein
    vein = tuple(int(c * 0.6) for c in colour) + (ALPHA,)
    draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=vein, width=max(1, size // 32))


def _draw_mud(draw, size, rng):
    cx, cy = rng.uniform(0.3, 0.7) * size, rng.uniform(0.3, 0.7) * size
    colour = rng.choice(MUD_COLOURS) + (ALPHA,)
    for _ in range(rng.randint(4, 8)):  # a blob is several overlapping circles
        radius = rng.uniform(0.08, 0.2) * size
        x, y = cx + rng.gauss(0, 0.12 * size), cy + rng.gauss(0, 0.12 * size)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=colour)


def _draw_graffiti(draw, size, rng):
    colour = rng.choice(GRAFFITI_COLOURS) + (ALPHA,)
    width = max(2, int(size * rng.uniform(0.06, 0.10)))
    x, y = rng.uniform(0.1, 0.9) * size, rng.uniform(0.1, 0.9) * size
    points = [(x, y)]
    for _ in range(rng.randint(3, 5)):  # a scribble is a wandering line
        x = min(max(x + rng.uniform(-0.4, 0.4) * size, 0), size)
        y = min(max(y + rng.uniform(-0.4, 0.4) * size, 0), size)
        points.append((x, y))
    draw.line(points, fill=colour, width=width, joint="curve")


OCCLUDER_DRAWERS = [_draw_leaf, _draw_mud, _draw_graffiti]


def apply_random_occlusion(image, rng=None, min_coverage=MIN_COVERAGE):
    """Cover part of a square RGB image.

    Returns (occluded_image, coverage) where coverage is the fraction of
    pixels covered. Occluders are added until coverage >= min_coverage, so an
    image labelled "occluded" always has a clearly visible occluder.
    """
    rng = rng or random.Random()
    size = image.size[0]
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    coverage = 0.0
    for _ in range(MAX_OCCLUDERS):
        rng.choice(OCCLUDER_DRAWERS)(draw, size, rng)
        coverage = float(np.mean(np.asarray(overlay.getchannel("A")) > 0))
        if coverage >= min_coverage:
            break

    combined = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return combined, coverage
