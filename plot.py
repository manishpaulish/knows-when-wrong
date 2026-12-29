"""Draws results.png from results.json."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400})
R = json.load(open("results.json"))
D = [("sciq", "SciQ\n(calibrated here)"), ("arc_easy", "ARC-Easy\n(new)"), ("obqa", "OpenBookQA\n(new)")]
K = [("confidence", "Model's own confidence", "#6B6B6B", "o"), ("probe", "Probe on activations", "#D98200", "^"), ("both", "Both together", "#0B5FA5", "s")]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained", width_ratios=[1.2, 1])
for di, (d, _) in enumerate(D):
    for mi, m in enumerate(("smol", "qwen")):
        x0 = di + (mi - .5) * .40
        for ki, (k, _, c, mk) in enumerate(K):
            v, lo, hi = R[m]["data"][d]["auroc"][k]
            a.errorbar(x0 + (ki - 1) * .10, v, yerr=[[v - lo], [hi - v]], color=c, marker=mk, ms=5, mfc=c if mi == 0 else "white", lw=1.1)
        for ki, (k, c, mk) in enumerate((("sciq_calibrated", "#B3261E", "D"), ("recalibrated", "#1B7F5C", "v"))):
            if d == "sciq" and ki: continue
            v = R[m]["limit"]["both|0.1"][f"{d}|{k}"]
            if v["answers_none"] == 1:
                if mi == 0: b.text(di, 1, "after reset:\nanswers none", ha="center", va="bottom", fontsize=8, color=c)
                continue
            e = 100 * v["mean_error"]; lo, hi = [100 * q for q in v["error_5_95"]]
            b.errorbar(x0 + (ki - .5) * .14 * (d != "sciq"), e, yerr=[[e - lo], [hi - e]], color=c, marker=mk, ms=5, mfc=c if mi == 0 else "white", lw=1.1)
a.axhline(.5, color="#999", lw=.8, ls="--", zorder=0); a.text(-.45, .49, "0.5 = guessing", ha="left", va="top", color="#5B5B5B", fontsize=8)
b.axhline(10, color="#333", lw=1, ls="--", zorder=0); b.text(-.45, 17, "dashed: promised\nlimit, 10%", ha="left", va="bottom", fontsize=8)
for ax in (a, b): ax.set_xticks(range(3), [t for _, t in D]); ax.set_xlim(-.5, 2.5)
a.set_ylim(.38, .95); a.set_ylabel("Error detection (AUROC)"); b.set_ylim(-2, 70); b.set_ylabel("Wrong among answered (%)")
key = lambda c, m, l, f=True: Line2D([], [], color=c, marker=m, lw=0, ms=5, mfc=c if f else "white", label=l)
a.legend(handles=[key(c, mk, l) for _, l, c, mk in K] + [key("k", "o", "filled: SmolLM2-360M"), key("k", "o", "open: Qwen2.5-0.5B", False)],
         loc="upper center", bbox_to_anchor=(.5, -.2), ncols=2, handletextpad=.3, columnspacing=1)
b.legend(handles=[key("#B3261E", "D", "Limit set on SciQ"), key("#1B7F5C", "v", "Limit reset on 500 new examples")],
         loc="upper center", bbox_to_anchor=(.5, -.2), handletextpad=.3)
a.set_title("a", loc="left", fontweight="bold", x=-.14); b.set_title("b", loc="left", fontweight="bold", x=-.16)
fig.savefig("results.png")
