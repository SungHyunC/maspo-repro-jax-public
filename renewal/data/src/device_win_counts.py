"""Recover JSBSim device win counts from the archived one-decimal rates."""

import numpy as np


def recover_jsbsim_wins(records):
    """Return the archived rows with integer baseline and device win counts.

    The documented 300-battle protocol spaces adjacent counts by 1/3 pp,
    so at most one count can round to a given 0.1 pp bin.
    """
    if not records["battles"].eq(300).all():
        raise ValueError("Expected 300 JSBSim battles per commander and condition")

    counts = records.copy()
    for source, target in (("win_none_pct", "wins_none"), ("win_device_pct", "wins_device")):
        rates = counts[source].to_numpy()
        if not np.isfinite(rates).all() or not ((0 <= rates) & (rates <= 100)).all():
            raise ValueError(f"Invalid JSBSim win percentages in {source}")
        tenths = np.rint(rates * 10).astype(int)
        wins = (tenths * 300 + 500) // 1000
        if not np.allclose(rates * 10, tenths, rtol=0, atol=1e-8) or (
            2 * np.abs(1000 * wins - 300 * tenths) >= 300
        ).any():
            raise ValueError(f"Win percentages in {source} do not round-trip to counts")
        counts[target] = wins
    return counts
