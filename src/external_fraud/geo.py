"""Geographic helpers for external fraud features."""

from __future__ import annotations

import numpy as np

# Earth mean radius in kilometres (WGS84 approximation).
_EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Great-circle distance in kilometres between two WGS84 points (vectorised)."""
    lat1_r = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1_r = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2_r = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2_r = np.radians(np.asarray(lon2, dtype=np.float64))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return (2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float64)
