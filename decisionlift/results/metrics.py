"""Shared numerical rules for DecisionLift's public scores and study analyses."""

import numpy as np

MINIMUM_HEADROOM = 0.02


def headroom_share(augmented, baseline):
    """Report the fraction of available improvement only with at least 0.02 headroom."""
    augmented, baseline = np.broadcast_arrays(np.asarray(augmented, float), np.asarray(baseline, float))
    result = np.full(baseline.shape, np.nan)
    eligible = np.isfinite(augmented) & np.isfinite(baseline) & (baseline <= 1.0 - MINIMUM_HEADROOM)
    return np.divide(augmented - baseline, 1.0 - baseline, out=result, where=eligible)
