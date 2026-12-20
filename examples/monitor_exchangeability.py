"""Detect a broken exchangeability assumption from the stream of conformal scores.

Residual scores |y - forecast| are fed to a power martingale. On a stationary stream it
stays small (false-alarm probability at most delta); when the forecast bias jumps or the
volatility ramps up, it fires, which is the signal to switch from split conformal to ACI.

Run: python examples/monitor_exchangeability.py
"""

from __future__ import annotations

import numpy as np

from predset import detect_change
from predset.datasets import drifting_stream

DELTA = 0.01
print(f"false-alarm bound delta = {DELTA}")
for drift, onset in (("none", None), ("level", 2500), ("volatility", None)):
    alarms, times = 0, []
    for seed in range(50):
        y, pred = drifting_stream(5000, drift=drift, seed=seed)
        t = detect_change(np.abs(y - pred), delta=DELTA, seed=seed)
        if t is not None:
            alarms += 1
            times.append(t)
    when = f", median alarm at t={int(np.median(times))}" if times else ""
    note = f" (break at t={onset})" if onset else ""
    print(f"{drift:<11}{note}: alarms in {alarms}/50 streams{when}")
