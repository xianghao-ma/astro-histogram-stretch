"""Fill missing RGB display pixels with measured monochrome values."""

import numpy as np


def fill_monochrome_gaps(rgb, rgb_valid, monochrome, monochrome_valid, fill_region):
    """Return the filled RGB image, its validity mask, and the fill mask.

    Inputs share one pixel grid. RGB is shaped (Y, X, 3), monochrome is a
    display plane on [0, 1], and all masks are boolean (Y, X) arrays.
    The original RGB values are preserved at every valid color pixel.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    monochrome = np.asarray(monochrome, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or monochrome.shape != rgb.shape[:2]:
        raise ValueError("Expected RGB (Y, X, 3) and monochrome (Y, X) on the same grid")

    rgb_valid = np.asarray(rgb_valid)
    monochrome_valid = np.asarray(monochrome_valid)
    fill_region = np.asarray(fill_region)
    if any(mask.dtype != np.bool_ or mask.shape != monochrome.shape
           for mask in (rgb_valid, monochrome_valid, fill_region)):
        raise ValueError("Validity and fill-region masks must be boolean (Y, X) arrays")

    color = rgb_valid & np.isfinite(rgb).all(axis=-1)
    gray = monochrome_valid & np.isfinite(monochrome) & (monochrome >= 0) & (monochrome <= 1)
    fill = fill_region & ~color & gray
    valid = color | fill

    result = rgb.copy()
    result[~valid] = np.nan
    result[fill] = monochrome[fill, None]
    return result, valid, fill
