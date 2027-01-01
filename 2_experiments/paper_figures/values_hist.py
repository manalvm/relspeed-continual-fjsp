"""Histograms of the speed value written on the machine nodes, over every test decision of the main experiment (12 seeds). -> values_hist.json"""
import io, json, zipfile
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
B = np.linspace(-3, 5, 161)
out, q = {}, {}
for f in ("Main run1.zip", "Main run, part 2.zip", "Main run, part 3.zip"):
    with zipfile.ZipFile(R / "main" / f) as z:
        for n in z.namelist():
            if n.endswith("evaluations.npz") and "/runs/" in n:
                with np.load(io.BytesIO(z.read(n))) as e:
                    for k in e.files:
                        if k.startswith("values|"):
                            v = e[k]; h = np.histogram(v, B)[0]
                            out[k[7:]] = out.get(k[7:], 0) + h; q.setdefault(k[7:], []).append([len(v), int((v < -3).sum() + (v > 5).sum()), float(v.mean())])
res = {k: dict(count=h.tolist(), n=sum(x[0] for x in q[k]), outside=sum(x[1] for x in q[k]), seeds=len(q[k]), mean=float(np.mean([x[2] for x in q[k]]))) for k, h in out.items()}
Path(__file__).with_name("values_hist.json").write_text(json.dumps(dict(edges=B.round(4).tolist(), hist=res)))
print({k: (v["n"], v["outside"], v["seeds"], round(v["mean"], 3)) for k, v in res.items()})
