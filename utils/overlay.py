import numpy as np


def heatmap_overlay(frame_rgb, cam):
    """Returns (heat_rgb uint8, overlay uint8): identical blend to the notebook (0.55 frame + 0.45 jet)."""
    from matplotlib import colormaps
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return heat, (0.55 * frame_rgb + 0.45 * heat).astype(np.uint8)
