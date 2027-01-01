import json, sys
import size_eval as S
S.TAG = "main"; S.F.MAIN_OPEN = True
S.F.SIZES["5x8"] = dict(jobs=5, ops=8, types=(0, 0, 1, 1, 1))
r = {x["seed"]: x for x in json.loads((S.HERE.parent / "main/main_result.json").read_text())["rows"]}[200]
import torch; torch.set_num_threads(6)
with S.fast_median(), S.factory("slower", "5x8"):
    for m, g, k in (("A_rel", "A", "A0_std_rel"), ("B_slow_rel", "B", "B1_slow_rel"), ("B_slow_est", "A", "A1_slow_est")):
        c = S.A.evaluate(S.load(200, m), g, "main", 1000, "cpu").mean(); print(m, g, round(float(c), 5), "main experiment", round(r[k], 5))
