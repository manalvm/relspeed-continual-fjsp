"""Table III of the paper: how far a regime change moves the absolute value e_m and the relative value z_m (numpy only, a few seconds).
Own speeds log-uniform in [0.65, 1.54], five machines, no noise. Shift: mean absolute change from regime A (log scale).
Outside: share of values beyond the range possible in A, |e| <= log range, |z| <= log(1.54 / 0.65)."""
import json
from pathlib import Path
import numpy as np

LO, HI, N = np.log(0.65), np.log(1.54), 200_000
CHANGE = {"B, standard": (3, 3, 1, 1, 1), "B', larger": (9, 9, 3, 3, 3), "C": (3, 3, 3, 1, 1)}
v = np.random.default_rng(0).uniform(LO, HI, (N, 5))
median, mean = (lambda x: x - np.median(x, 1, keepdims=True)), (lambda x: x - x.mean(1, keepdims=True))
out = {}
for name, c in CHANGE.items():
    e = v + np.log(c)
    z = median(e)
    out[name] = dict(shift_absolute=abs(e - v).mean(), shift_R=abs(z - median(v)).mean(), shift_mean_reference=abs(mean(e) - mean(v)).mean(),
                     outside_absolute=100 * ((e < LO) | (e > HI)).mean(), outside_R=100 * (abs(z) > HI - LO).mean())
    print(name, {k: round(float(x), 2) for k, x in out[name].items()})
Path(__file__).with_name("shift_table.json").write_text(json.dumps(out, indent=1, default=float))
