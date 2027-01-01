"""All data figures of the paper, from the result files only. Vector PDF. Run: python make_figures.py"""
import contextlib, io, json, math, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
J = lambda p: json.loads((ROOT / p).read_text(encoding="utf8"))
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#e3e3e3"
COL = {"none": "#2a6fbb", "est": "#e0702c", "rel": "#0a9a78"}
MARK = {"none": "s", "est": "^", "rel": "o"}
NAME = {"none": "None", "est": "Estimate", "rel": "RelSpeed (ours)"}
GREY = "#8c8c8c"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": "#9a9a9a", "axes.linewidth": .6,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "pdf.fonttype": 42, "legend.frameon": False,
                     "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
ONE, TWO = 3.45, 7.1                                    # column and text width in inches
MAIN = J("main/main_result.json")
ROWS = MAIN["rows"]


AGENTS = ("None", "Estimate", "Est.", "RelSpeed", "Rel.", "Replay", "Frozen GNN", "One number", "Two columns", "L2-SP", "EWC")


def save(fig, name):
    fig.canvas.draw()
    for x in fig.findobj(matplotlib.text.Text):
        if x.get_text().startswith(AGENTS): x.set_family("Arial"); x.set_fontsize(x.get_fontsize() * .92)
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(HERE / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def dots(ax, y, v, c, m, size=13, spread=.2, median=True, horizontal=True):
    v = np.asarray(v); jit = np.linspace(-spread, spread, len(v))
    a, b = (v, y + jit) if horizontal else (y + jit, v)
    ax.scatter(a, b, s=size, color=c, marker=m, edgecolor="white", lw=.4, zorder=3)
    if median:
        md = np.median(v)
        x = ([md, md], [y - spread - .14, y + spread + .14])
        ax.plot(*(x if horizontal else x[::-1]), color=INK, lw=1.3, zorder=4)


# ---------------------------------------------------------------- 1. hook
def hook():
    s = np.array([.80, 1.25, .95, 1.40, .72])                       # one example draw of the own speeds
    c = {"A": np.ones(5), "B": np.array([3, 3, 1, 1, 1.]), "B'": np.array([9, 9, 3, 3, 3.])}
    lo, hi = math.log(.65), math.log(1.54)
    fig, axs = plt.subplots(1, 2, figsize=(ONE, 1.7), gridspec_kw=dict(wspace=.12))
    for ax, form, band in zip(axs, ("abs", "rel"), ((lo, hi), (lo - hi, hi - lo))):
        ax.axhspan(*band, color="#dfe9f3" if form == "abs" else "#dcf0ea", lw=0, zorder=0)
        for i, g in enumerate(c):
            e = np.log(s * c[g]); v = e if form == "abs" else e - np.median(e)
            inside = (v >= band[0] - 1e-9) & (v <= band[1] + 1e-9)
            x = i + np.linspace(-.22, .22, 5)
            col = COL["est"] if form == "abs" else COL["rel"]
            ax.scatter(x[inside], v[inside], s=16, color=col, edgecolor="white", lw=.4, zorder=3)
            ax.scatter(x[~inside], v[~inside], s=16, facecolor="white", edgecolor=col, lw=1, zorder=3)
        ax.set_xticks(range(3), ["A", "B", "B$'$"]); ax.set_xlim(-.5, 2.5); ax.set_ylim(-1.15, 2.85); ax.grid(axis="x", visible=False)
        ax.set_title("(a) Absolute, $e_m$" if form == "abs" else r"(b) Relative, $z_m=e_m-\mathrm{med}_k\,e_k$", loc="left", color=INK, fontsize=8)
    axs[0].set_ylabel("value on node"); axs[1].tick_params(labelleft=False)
    axs[1].text(2.42, 2.75, "band: values possible in A\nhollow: outside it", ha="right", va="top", fontsize=6.8, color=MUTED, linespacing=1.15)
    save(fig, "fig_hook")


# ---------------------------------------------------------------- 2. main result, one mark per seed
def main_result():
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.35), gridspec_kw=dict(width_ratios=(1.35, 1), wspace=.52))
    order = [("none", "None (fine-tuning)"), ("frozen", "Frozen GNN"), ("two", "Two columns$^\\dagger$"), ("one", "One number$^\\dagger$"),
             ("replay", "Replay"), ("est", "Estimate"), ("rel", "RelSpeed (ours)")]
    ax = axes[0]
    for y, (k, n) in zip(range(6, -1, -1), order):
        v = [r[f"F_std_{k}"] for r in ROWS]
        dots(ax, y, v, COL.get(k, GREY), MARK.get(k, "D"), size=14 if k in COL else 10)
        ax.text(21.2, y, f"{np.mean(v):.1f}", va="center", color=INK)
    ax.text(21.2, 6.75, "mean", color=MUTED, fontsize=7)
    ax.set_yticks(range(6, -1, -1), [n for _, n in order], color=INK); ax.set_xlim(-1.5, 21); ax.set_ylim(-.6, 6.6)
    ax.set_title("(a) Standard change B", loc="left"); ax.set_xlabel("Forgetting of A (%)"); ax.grid(axis="y", visible=False); ax.axvline(0, color=MUTED, lw=.6)
    ax = axes[1]
    for y, k in zip((2, 1, 0), ("none", "est", "rel")):
        v = [r[f"F_slow_{k}"] for r in ROWS]
        dots(ax, y, v, COL[k], MARK[k], size=14, spread=.24)
        ax.text(430, y, f"{np.mean(v):.1f} / {np.median(v):.1f}", va="center", color=INK)
    ax.text(430, 2.62, "mean / median", color=MUTED, fontsize=7)
    ax.set_yticks((2, 1, 0), ["None", "Estimate", "RelSpeed (ours)"], color=INK); ax.set_ylim(-.5, 2.55)
    ax.set_xscale("symlog", linthresh=3, linscale=.8); ax.set_xlim(-1, 400); ax.minorticks_off()
    ax.set_xticks([0, 1, 3, 10, 30, 100, 300], ["0", "1", "3", "10", "30", "100", "300"]); ax.grid(axis="y", visible=False)
    ax.set_title("(b) Larger change B$'$ (log scale)", loc="left"); ax.set_xlabel("Forgetting of A (%)")
    save(fig, "fig_main")


# ---------------------------------------------------------------- 3. retention along training
def curves():
    c = J("paper_figures/curves_seeds.json")
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 1.95), gridspec_kw=dict(wspace=.34))
    for ax, (ch, part, t) in zip(axes, (("std", "A", "(a) Old regime A"), ("std", "B", "(b) New regime B"),
                                        ("slow", "A", "(c) Old regime A"), ("slow", "B", "(d) New regime B$'$"))):
        for k in ("none", "est", "rel"):
            d = c[f"B_{ch}_{k}"]
            x, v = np.array(d["episode"]) / 1000, np.array(d[part])
            ax.fill_between(x, *np.percentile(v, (25, 75), axis=0), color=COL[k], alpha=.2, lw=0)
            ax.plot(x, np.median(v, 0), color=COL[k], lw=1.4, marker=MARK[k], ms=3, markevery=4, mec="white", mew=.3, label=NAME[k])
        ax.set_title(t, loc="left", fontsize=8); ax.set_xlabel("episodes (thousands)"); ax.set_xticks((0, 25, 50))
    for i, t in ((0, "while training on B"), (2, "while training on B$'$")):
        axes[i].text(1.17, 1.2, t, transform=axes[i].transAxes, ha="center", color=INK, fontsize=9)
    axes[0].set_ylabel("cost (lower is better)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(2.55, -.27), ncol=3, columnspacing=2)
    save(fig, "fig_curves")


# ---------------------------------------------------------------- 4. stability against plasticity
def tradeoff():
    st, four = J("stability_exp/stability_result.json")["arms"], J("four_exp/four_result.json")["tables"]["baselines"]
    m = lambda k: (np.mean([r[f"F_std_{k}"] for r in ROWS]), np.mean([r[f"B1_std_{k}"] for r in ROWS]))
    pts = [("None", *m("none"), "none", (-5, -9), "right"), ("Frozen GNN", *m("frozen"), None, (-3, -10), "right"), ("Replay", *m("replay"), None, (6, -3), "left"),
           ("Estimate", *m("est"), "est", (6, 3), "left"), ("RelSpeed (ours)", *m("rel"), "rel", (6, -7), "left")]
    for n, k, off, ha in (("lr $3{\\times}10^{-4}$", "None lr 3e-4", (-5, -9), "right"), ("lr $10^{-4}$", "None lr 1e-4", (-5, -5), "right"),
                          ("L2-SP 0.03", "L2-SP 0.03", (5, 2), "left"), ("L2-SP 0.3", "L2-SP 0.3", (5, 1), "left")):
        pts.append((n, st[k]["forgetting"][0], st[k]["cost_B"][0], None, off, ha))
    for n, k, off in (("EWC", "ewc1", (5, 0)), ("EWC $\\times 10$", "ewc10", (5, 3))):
        pts.append((n, four[k]["forgetting"][0], four[k]["cost_B"][0], None, off, "left"))
    fig, ax = plt.subplots(figsize=(ONE, 2.35))
    for n, x, y, k, off, ha in pts:
        ax.scatter(x, y, s=34 if k else 22, color=COL.get(k, GREY), marker=MARK.get(k, "D"), edgecolor="white", lw=.5, zorder=3)
        ax.annotate(n, (x, y), xytext=off, textcoords="offset points", fontsize=7, ha=ha, color=INK)
    ax.annotate("", (.80, .07), (.90, .19), xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=.8))
    ax.text(.905, .18, "better", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.set_xlabel("Forgetting of A (%)"); ax.set_ylabel("Cost in B after training"); ax.set_xlim(-.8, 14.2); ax.set_ylim(3.53, 3.985)
    save(fig, "fig_tradeoff")


# ---------------------------------------------------------------- 5. sequence A, B, C
def sequence():
    f = J("final_exp/final_result.json")["sequence"]
    fig, ax = plt.subplots(figsize=(ONE, 1.85))
    for k in ("none", "est", "rel"):
        v = [0, f[k]["forgetting_A_after_B"][0], f[k]["forgetting_A_after_C"][0]]
        ax.plot(range(3), v, color=COL[k], lw=1.4, marker=MARK[k], ms=5, mec="white", mew=.5)
        ax.text(2.07, v[-1] + (.35 if k == "est" else -.35 if k == "none" else 0), f"{NAME[k]}: {v[-1]:.1f}", va="center", color=INK, fontsize=7.5)
    ax.set_xticks(range(3), ["after A", "after B\nmachines 0, 1 slow", "after C\nmachines 0, 1, 2 slow"]); ax.set_xlim(-.15, 2.75)
    ax.set_ylabel("Forgetting of A (%)")
    save(fig, "fig_sequence")


# ---------------------------------------------------------------- 6. causal test and sensitivity
def four():
    sys.argv = ["analyse_four.py"]
    g = {"__file__": str(ROOT / "four_exp/analyse_four.py"), "__name__": "x"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec((ROOT / "four_exp/analyse_four.py").read_text(encoding="utf8"), g)
    F, S, H, ci = g["F"], g["SEEDS"], g["HYPER"], g["ci"]
    rows = [("RelSpeed", "main_slow_rel", "rel"), ("RelSpeed $+\\log 3$", "rel_plus3", "rel"), ("RelSpeed $+\\log 9$", "rel_plus9", "rel"),
            ("Estimate", "main_slow_est", "est"), ("Estimate $-\\log 3$", "est_minus3", "est")]
    fig, ax = plt.subplots(figsize=(ONE, 2.25))
    for y, (n, k, c) in zip((5, 4, 3, 1.6, .6), rows):
        v = [F[k][s] for s in S]
        dots(ax, y, v, COL[c], MARK[c], size=15)
        ax.text(430, y, f"{np.median(v):.1f}", va="center", color=INK)
    ax.text(430, 5.62, "median", fontsize=7, color=MUTED)
    ax.set_xscale("symlog", linthresh=3, linscale=.8); ax.set_xlim(-1, 400); ax.set_ylim(.05, 5.55); ax.minorticks_off()
    ax.set_xticks([0, 1, 3, 10, 30, 100, 300], ["0", "1", "3", "10", "30", "100", "300"]); ax.grid(axis="y", visible=False)
    ax.set_yticks((5, 4, 3, 1.6, .6), [r[0] for r in rows], color=INK); ax.set_xlabel("Forgetting of A (%), one mark per seed")
    save(fig, "fig_causal")

    V = [("Window 1", "w1"), ("Window 3", "w3"), ("Window 5 (default)", None), ("Window 10", "w10"), ("Window 20", "w20"), ("Mean, not median", "mean"), ("No recency feature", "norec")]
    L = [(r"lr $3\times10^{-3}$", "lr3e-3"), (r"lr $3\times10^{-4}$", "lr3e-4"), (r"lr $10^{-4}$", "lr1e-4")]
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.2), sharey=True, gridspec_kw=dict(wspace=.1))
    for ax, c, t in zip(axes, ("std", "slow"), ("(a) Standard change B", "(b) Larger change B$'$")):
        for y, (n, v) in enumerate(V + (L if c == "std" else [])):
            k = v if v and v.startswith("lr") else f"{c}_{v}" if v else f"main_{c}_rel"
            m, lo, hi = ci([F[k][s] for s in H]); col = GREY if v else COL["rel"]
            ax.plot([lo, hi], [-y, -y], color=col, lw=1.4); ax.scatter([m], [-y], s=24, color=col, edgecolor="white", lw=.5, zorder=3)
            ax.text(3.0, -y, f"{m:.1f}", va="center", ha="right", color=INK)
        ax.axvline(0, color=MUTED, lw=.6); ax.set_title(t, loc="left"); ax.set_xlabel("Forgetting of A (%), mean and 95% CI, 6 seeds"); ax.set_xlim(-1, 3.05)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([-i for i in range(10)], [n for n, _ in V + L], color=INK)
    axes[1].text(-.9, -8, "learning rates were varied\nunder the standard change only", color=MUTED, fontsize=7.5, va="center", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    save(fig, "fig_sensitivity")


# ---------------------------------------------------------------- 7. transfer against forgetting
def transfer():
    t = J("g5/transfer_check.json")["arm_means"]
    fig, ax = plt.subplots(figsize=(ONE, 2.35)); ax.set_ylim(-1.8, 18)
    for k, v in t.items():
        ch, form = k.split("_", 1)
        ax.scatter(v["B0"], v["F"], s=32, color=COL.get(form, GREY), marker="o" if ch == "std" else "s", edgecolor="white", lw=.6, zorder=3)
    for text, k, off in (("RelSpeed, both changes", "std_rel", (-3, -11)), ("Estimate, B", "std_est", (5, 3)), ("Estimate, B$'$", "slow_est", (-50, 0)), ("None", "std_none", (-8, 7)),
                         ("further encodings", "std_f2", (-30, -11))):
        ax.annotate(text, (t[k]["B0"], t[k]["F"]), xytext=off, textcoords="offset points", fontsize=7, color=INK)
    ax.scatter([], [], s=24, color=MUTED, marker="o", label="standard change B"); ax.scatter([], [], s=24, color=MUTED, marker="s", label="larger change B$'$")
    ax.legend(loc="center right", handletextpad=.2)
    ax.set_xlabel("Zero-shot cost in the new regime, $B_0$"); ax.set_ylabel("Forgetting of A (%)")
    save(fig, "fig_transfer")


# ---------------------------------------------------------------- 8. distribution of the written values
def values():
    d = J("paper_figures/values_hist.json"); e = np.array(d["edges"]); x = (e[1:] + e[:-1]) / 2; h = d["hist"]
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 2.6), sharex=True, gridspec_kw=dict(hspace=.4))
    for ax, k, t in zip(axes, ("est", "rel"), ("(a) Absolute, $e_m$", "(b) Relative, $z_m$")):
        for key, c, ls, n in ((f"A_{k}|A", GREY, "-", "A"), (f"B_slow_{k}|B", COL[k], "-", "B$'$"), (f"B_std_{k}|B", INK, "--", "B")):
            p = np.array(h[key]["count"]) / h[key]["n"] / (e[1] - e[0])
            if n == "A": ax.fill_between(x, p, color="#d9d9d9", lw=0, label="A")
            else: ax.plot(x, p, color=c, ls=ls, lw=1.3, label=n)
        ax.set_title(t, loc="left"); ax.set_yticks([]); ax.set_ylabel("Density"); ax.grid(axis="y", visible=False); ax.set_ylim(0)
        ax.legend(loc="upper right", ncol=3, bbox_to_anchor=(1.02, 1.24), columnspacing=1, handlelength=2.2)
    axes[1].set_xlim(-1.5, 3.2); axes[1].set_xlabel("value written on the machine node (log scale of the slowdown)")
    save(fig, "fig_values")


# ---------------------------------------------------------------- 9. published instances, varied training
def published():
    v, x = J("varied_exp/varied_result.json"), J("varied_exp/extra_stats.json")
    fam = [("Fattahi", [f"mfjs{i:02d}" for i in range(1, 11)]), ("Kacem", [f"k{i}" for i in range(1, 5)]), ("Dauzère-Pérès & Paulli", [f"dpp{i:02d}" for i in range(1, 7)])]
    fig, axes = plt.subplots(2, 1, figsize=(TWO, 3.1), sharex=True, gridspec_kw=dict(hspace=.24))
    for ax, c, t in zip(axes, ("std", "slow"), ("(a) Standard change B", "(b) Larger change B$'$")):
        pos, ticks, lab = 0, [], []
        for name, ws in fam:
            start = pos
            for w in ws:
                r = v["per_instance"][w]
                ax.plot([pos, pos], [r[f"{c}_rel"], r[f"{c}_none"]], color="#d2d2d2", lw=1, zorder=1)
                for k in ("none", "est", "rel"): ax.scatter(pos, r[f"{c}_{k}"], s=22, color=COL[k], marker=MARK[k], edgecolor="white", lw=.4, zorder=3)
                ticks.append(pos); lab.append({"m": w[-2:], "k": w[1:], "d": w[-2:] + "a"}[w[0]]); pos += 1
            if ax is axes[1]: ax.text((start + pos - 1) / 2, -14.5, name, ha="center", va="top", color=INK)
            pos += 1
        ax.set_xticks(ticks, lab); ax.set_ylabel("Forgetting of A (%)"); ax.set_title(t, loc="left"); ax.axhline(0, color=MUTED, lw=.6); ax.grid(axis="x", visible=False); ax.set_xlim(-.8, pos - 1.2); ax.set_ylim(-5, 48)
        axr = ax.inset_axes([1.035, 0, .16, 1]); axr.set_ylim(-5, 48); axr.set_xlim(-.6, 2.6); axr.grid(axis="x", visible=False); axr.tick_params(labelleft=False)
        for i, k in enumerate(("none", "est", "rel")): dots(axr, i, x["forgetting_seeds"][f"heldout_{c}_{k}"], COL[k], MARK[k], size=11, spread=.22, horizontal=False)
        axr.axhline(0, color=MUTED, lw=.6); axr.set_xticks(range(3), ["None", "Est.", "Rel."] if ax is axes[1] else ["", "", ""], color=INK); axr.set_title("per seed", loc="left", fontsize=7.5)
    axes[0].legend(handles=[plt.Line2D([], [], color=COL[k], marker=MARK[k], ls="", ms=4.5, label=NAME[k]) for k in ("none", "est", "rel")], loc="upper right", ncol=3, bbox_to_anchor=(1, 1.2))
    save(fig, "fig_published")


# ---------------------------------------------------------------- 10. one training factory against varied training factories (mk01-mk10)
def training_range():
    raw = J("benchmark_exp/bench_raw.json"); C = {(r["seed"], r["name"]): r["cost"] for r in raw["rows"]}
    MK, S = [f"mk{i:02d}" for i in range(1, 11)], range(200, 212)
    old = lambda c, k: [np.mean([100 * (C[s, w][f"B_{c}_{k}|A"] / C[s, w][f"A_{k}|A"] - 1) for w in MK]) for s in S]
    new = J("varied_exp/extra_stats.json")["forgetting_seeds"]
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 2.2), sharey=True, gridspec_kw=dict(wspace=.12))
    for ax, c, t in zip(axes, ("std", "slow"), ("(a) B", "(b) B$'$")):
        for x0, src in ((0, old), (2.6, None)):
            for i, k in enumerate(("none", "rel")):
                dots(ax, x0 + i, old(c, k) if src else new[f"mk_{c}_{k}"], COL[k], MARK[k], size=13, spread=.24, horizontal=False)
        ax.set_xticks((.5, 3.1), ["one\nfactory", "varied\nfactories"], color=INK); ax.set_title(t, loc="left"); ax.set_xlim(-.6, 4.2); ax.grid(axis="x", visible=False); ax.axhline(0, color=MUTED, lw=.6)
    axes[0].set_ylabel("Forgetting of A (%)")
    axes[1].legend(handles=[plt.Line2D([], [], color=COL[k], marker=MARK[k], ls="", ms=4.5, label=NAME[k]) for k in ("none", "rel")], loc="upper right", handletextpad=.1, bbox_to_anchor=(1.03, 1.02))
    save(fig, "fig_training_range")
    print("mk, one factory, medians", {(c, k): round(float(np.median(old(c, k))), 2) for c in ("std", "slow") for k in ("none", "rel")})


for f in (hook, main_result, curves, tradeoff, sequence, four, transfer, values, published, training_range):
    f()
print("figures written")
