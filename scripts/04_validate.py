from _common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dvv import market, validation as V

mk = market.load_market()
out = {}
out["benchmark"] = V.bench_rows(mk, mc_paths=1_000_000)
out["parity"] = V.parity_rows(mk, mc_paths=1_000_000)
out["greeks"] = V.greek_rows(mk)
hw_rows, hw_info = V.hw_rows(mk, mc_paths=400_000, tree_ref_steps=192)
out["hull_white"] = hw_rows
out["hull_white_info"] = hw_info
out["stress"] = V.stress_rows(mk)
conv, slope = V.convergence(mk)
out["mc_convergence"] = {"rows": conv, "log_log_slope": slope}
hwc = V.hw_convergence(mk, hw_info["a"], hw_info["sigma"])
out["hw_convergence"] = hwc
save("validation.json", out)

for k in ("benchmark", "parity", "greeks", "hull_white", "stress"):
    rows = out[k]
    print(k, len(rows), "failed:", [r["check"] for r in rows if not r["passed"]])
print("MC slope", slope)

x = [r["paths"] for r in conv]; y = [r["se_mean"] for r in conv]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].loglog(x, y, "o-", label="MC standard error")
ax[0].loglog(x, [y[0] * (x[0] / n) ** 0.5 for n in x], "--", label="1/sqrt(N)")
ax[0].set_xlabel("paths"); ax[0].set_ylabel("standard error (USD)"); ax[0].set_title("Up-and-out call: MC convergence"); ax[0].legend()
st = [r["steps_per_year"] for r in hwc]
ax[1].semilogx(st, [r["european_rel_error"] * 100 for r in hwc], "o-")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel("tree steps per year"); ax[1].set_ylabel("tree vs Jamshidian (%)"); ax[1].set_title("Hull-White tree, 1y5y European")
fig.tight_layout(); fig.savefig(FIG / "convergence.png", dpi=130)
