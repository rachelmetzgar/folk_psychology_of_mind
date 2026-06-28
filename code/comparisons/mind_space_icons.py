"""Shared icon-plotting helper for the per-model mind-space figure (Fig 2).

Plots each entity at its (Agency, Experience) coordinate using the Gray-style
entity icon bundled in `code/entities/entity_icons/`, applies minimal jitter
(only when icons would visually overlap), and draws a y=x reference diagonal in
blue.
"""
from pathlib import Path

import numpy as np
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# Icons are bundled in the repo (github/code/entities/entity_icons/).
ICON_DIR = Path(__file__).resolve().parents[1] / "entities" / "entity_icons"

ENTITY_TO_ICON = {
    "dead_woman":   "dead_woman.png",
    "frog":         "frog.png",
    "robot":        "robot.png",
    "fetus":        "fetus.png",
    "pvs_patient":  "PVS_patient.png",
    "god":          "god.png",
    "dog":          "dog.png",
    "chimpanzee":   "chimpanzee.png",
    "baby":         "baby.png",
    "girl":         "girl.png",
    "adult_woman":  "woman.png",
    "adult_man":    "man.png",
    "you_self":     "you.png",
}

DIAG_COLOR = "#3b7dd8"
LEADER_COLOR = "0.55"
ICON_ZOOM = 0.10
TARGET_PX = 250
JITTER_THRESHOLD = 0.095


def _jitter(coords, threshold=JITTER_THRESHOLD, seed=42):
    rng = np.random.default_rng(seed)
    items = [(k, np.array(v, float)) for k, v in coords.items()]
    for _ in range(80):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = items[j][1] - items[i][1]
                dist = np.linalg.norm(d)
                if 1e-9 < dist < threshold:
                    if abs(d[0]) < 1e-6:
                        d = np.array([threshold * 0.5, d[1]])
                        dist = np.linalg.norm(d)
                    push = (threshold - dist) / 2 * d / (dist + 1e-9)
                    items[i][1][:] -= push
                    items[j][1][:] += push
                    moved = True
                elif dist < 1e-9:
                    a = rng.uniform(0, 2 * np.pi)
                    items[i][1][:] -= threshold / 2 * np.array([np.cos(a), np.sin(a)])
                    items[j][1][:] += threshold / 2 * np.array([np.cos(a), np.sin(a)])
                    moved = True
        if not moved:
            break
    return {k: tuple(v) for k, v in items}


def plot_entity_icons(ax, coords, zoom=ICON_ZOOM, jitter_threshold=JITTER_THRESHOLD):
    """Render the iconified mind-space scatter on `ax`.

    coords: dict entity_key -> (agency_0_1, experience_0_1). Entities with
            NaN coords are skipped.
    """
    valid = {k: v for k, v in coords.items()
             if np.isfinite(v[0]) and np.isfinite(v[1])}
    placed = _jitter(valid, threshold=jitter_threshold) if jitter_threshold else valid

    ax.plot([0, 1], [0, 1], "--", color=DIAG_COLOR, lw=1.0, alpha=0.7, zorder=1)

    for entity, (x, y) in valid.items():
        nx, ny = placed[entity]
        if (nx, ny) != (x, y):
            ax.plot([x, nx], [y, ny], "-", color=LEADER_COLOR, lw=0.5, zorder=2)
            ax.plot(x, y, "o", color=LEADER_COLOR, ms=2.5, zorder=3)
        img = mpimg.imread(str(ICON_DIR / ENTITY_TO_ICON[entity]))
        max_px = max(img.shape[0], img.shape[1])
        per_icon_zoom = zoom * (TARGET_PX / max_px)
        im = OffsetImage(img, zoom=per_icon_zoom, interpolation="lanczos")
        ax.add_artist(AnnotationBbox(im, (nx, ny), frameon=False, pad=0,
                                     box_alignment=(0.5, 0.5), zorder=4))
