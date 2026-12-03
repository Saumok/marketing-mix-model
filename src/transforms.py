"""Media transformations used in marketing mix modeling."""
import numpy as np


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Carry-over effect: part of this week's ad impact continues into later weeks.

    adstock[t] = x[t] + decay * adstock[t-1]
    decay = 0 means no carry-over; decay = 0.7 means 70% of the effect carries into next week.
    """
    out = np.zeros_like(x, dtype=float)
    carry = 0.0
    for t, value in enumerate(x):
        carry = value + decay * carry
        out[t] = carry
    return out


def hill_saturation(x: np.ndarray, half_sat: float, shape: float) -> np.ndarray:
    """Diminishing returns: each extra rupee of spend adds less than the one before.

    x is scaled to 0..1 first. half_sat is the (scaled) spend level that reaches half of
    the maximum effect; shape controls how S-shaped the curve is.
    """
    x = np.clip(x, 0, None)
    return x**shape / (x**shape + half_sat**shape + 1e-12)


def transform_channel(spend: np.ndarray, decay: float, half_sat: float, shape: float, scale: float) -> np.ndarray:
    """Adstock first, then scale by a fixed reference value, then saturation."""
    adstocked = geometric_adstock(spend, decay)
    return hill_saturation(adstocked / scale, half_sat, shape)
