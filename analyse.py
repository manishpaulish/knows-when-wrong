"""Can we tell when a language model is wrong, and can we put a limit on it?

Fixed before looking at results:
  SciQ is split once: 3000 questions train the detectors, the other 3000 are held out.
  Detectors: confidence (from the four option scores), probe (logistic regression on
  activations, depth chosen by cross-validation on the training part), both together.
  Controls: a detector that sees only the words, and a probe trained on shuffled labels.
  Transfer: the same detectors, unchanged, on ARC-Easy and OpenBookQA.
  Limit: answer only above a threshold, chosen so that the error rate among answered
  questions is at most ALPHA with probability 1 - DELTA (exact binomial, fixed-sequence test).
"""
import sys, json, numpy as np
from scipy.stats import binom
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D, OUT = sys.argv[1], sys.argv[2]
DELTA, ALPHAS, SPLITS = 0.10, (0.05, 0.10), 500
CV = StratifiedKFold(5, shuffle=True, random_state=0)
def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

def conf_features(z):
    a = np.sort(z["S"] / z["chars"], 1)[:, ::-1]                   # per character, best first
    p = np.exp(z["S"] - z["S"].max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    own = p[np.arange(len(p)), z["ans"]]
    ent = -(p * np.log(p + 1e-12)).sum(1)
    return np.c_[a[:, 0], a[:, 0] - a[:, 1], a[:, 0] - a[:, 2], own, ent]

def auc_ci(y, s, rng, B=1000):
    b = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].mean() < 1: b.append(roc_auc_score(y[i], s[i]))
    return [float(roc_auc_score(y, s)), *map(float, np.percentile(b, [2.5, 97.5]))]

def threshold(s, wrong, grid, alpha):
    """Walk from strict to lenient; stop at the first threshold we cannot certify."""
    ok = np.inf
    for t in grid:
        m = s >= t
        if binom.cdf(wrong[m].sum(), m.sum(), alpha) > DELTA: break
        ok = t
    return ok

def risk(s, wrong, t):
    m = s >= t
    return (float(wrong[m].mean()) if m.any() else 0.0), float(m.mean())

res = {}
for tag in ("smol", "qwen"):
    rng = np.random.default_rng(0)
    Z = {d: dict(np.load(f"{D}/{tag}_{d}.npz")) for d in ("sciq", "arc_easy", "obqa")}
    Y = {d: (z["ans"] == z["gold"]).astype(int) for d, z in Z.items()}     # 1 = answered correctly
    F = {d: conf_features(z) for d, z in Z.items()}
    perm = rng.permutation(len(Y["sciq"])); tr, ho = perm[:3000], perm[3000:]
    z, y = Z["sciq"], Y["sciq"]
    # depth and regularisation by cross-validated AUROC on the training part only
    grid = [(roc_auc_score(y[tr], cross_val_predict(lr(C), z["H"][tr, l].astype(np.float32), y[tr], cv=CV, method="decision_function")), l, C)
            for l in range(z["H"].shape[1]) for C in (1e-4, 1e-3, 1e-2)]
    best, L, C = max(grid)
    X = {d: q["H"][:, L].astype(np.float32) for d, q in Z.items()}
    probe, conf = lr(C).fit(X["sciq"][tr], y[tr]), lr(1.0).fit(F["sciq"][tr], y[tr])
    oof = cross_val_predict(lr(C), X["sciq"][tr], y[tr], cv=CV, method="decision_function")
    both = lr(1.0).fit(np.c_[F["sciq"][tr], oof], y[tr])
    words = make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=1.0, max_iter=3000)).fit(z["text"][tr], y[tr])
    shuf = lr(C).fit(X["sciq"][tr], rng.permutation(y[tr]))
    r = dict(depth_layer=int(z["layers"][L]), C=C, cv_auroc=float(best), data={})
    score = {}
    for d in Z:
        i = ho if d == "sciq" else np.arange(len(Y[d]))
        pr = probe.decision_function(X[d][i])
        s = dict(confidence=conf.decision_function(F[d][i]), probe=pr, both=both.decision_function(np.c_[F[d][i], pr]),
                 words=words.decision_function(Z[d]["text"][i]), shuffled=shuf.decision_function(X[d][i]))
        yy = Y[d][i]; score[d] = (s, yy)
        top = s["confidence"] >= np.median(s["confidence"])                 # the model's confident half
        r["data"][d] = dict(n=int(len(i)), accuracy=float(yy.mean()),
            auroc={k: auc_ci(yy, v, rng) for k, v in s.items()},
            confident_half=dict(error=float(1 - yy[top].mean()), n_wrong=int((1 - yy[top]).sum()),
                                auroc={k: auc_ci(yy[top], s[k][top], rng) for k in ("confidence", "probe", "both", "words")}))
        bs = []                                                              # paired bootstrap: both minus confidence
        for _ in range(1000):
            j = rng.integers(0, len(yy), len(yy)); bs.append(roc_auc_score(yy[j], s["both"][j]) - roc_auc_score(yy[j], s["confidence"][j]))
        r["data"][d]["both_minus_confidence"] = [float(roc_auc_score(yy, s["both"]) - roc_auc_score(yy, s["confidence"])), *map(float, np.percentile(bs, [2.5, 97.5]))]
    # RAW: largest share answered with observed error <= 10% on held-out data, ignoring the guarantee,
    # and the same guarantee with a Bonferroni search over all 20 thresholds instead of the stepwise one
    def raw(s_, w_, a=0.10):
        o = np.argsort(-s_); e = np.cumsum(w_[o]) / np.arange(1, len(o) + 1); k = np.where(e <= a)[0]
        return float((k.max() + 1) / len(o)) if len(k) else 0.0
    def bonf(s_, w_, g_, a=0.10):
        t_ = [t for t in g_ if (s_ >= t).any() and binom.cdf(w_[s_ >= t].sum(), (s_ >= t).sum(), a) <= DELTA / len(g_)]
        return min(t_) if t_ else np.inf
    r["raw_share_at_10pct"] = {d: {k: raw(score[d][0][k], 1 - score[d][1]) for k in ("confidence", "both")} for d in Z}
    # the limit
    r["limit"] = {}
    strain = dict(confidence=cross_val_predict(lr(1.0), F["sciq"][tr], y[tr], cv=CV, method="decision_function"))
    strain["both"] = cross_val_predict(lr(1.0), np.c_[F["sciq"][tr], oof], y[tr], cv=CV, method="decision_function")
    for k in ("confidence", "both"):
        g = np.quantile(strain[k], 1 - np.arange(0.05, 1.0001, 0.05))        # 20 thresholds, strict to lenient, from training data
        s0, w0 = score["sciq"][0][k], 1 - score["sciq"][1]
        rb = np.random.default_rng(1); B = []
        for _ in range(SPLITS):
            q = rb.permutation(len(s0)); B.append(risk(s0[q[1500:]], w0[q[1500:]], bonf(s0[q[:1500]], w0[q[:1500]], g)))
        r.setdefault("bonferroni_sciq_10pct", {})[k] = dict(mean_error=float(np.mean([v[0] for v in B])), mean_answered=float(np.mean([v[1] for v in B])), over_limit=float(np.mean([v[0] > 0.10 for v in B])))
        for a in ALPHAS:
            acc = {f"{d}|{m}": [] for d in Z for m in ("sciq_calibrated", "recalibrated")}
            for _ in range(SPLITS):
                q = rng.permutation(len(s0)); c, t = q[:1500], q[1500:]
                th = threshold(s0[c], w0[c], g, a)
                acc["sciq|sciq_calibrated"].append(risk(s0[t], w0[t], th))
                for d in ("arc_easy", "obqa"):
                    sd, wd = score[d][0][k], 1 - score[d][1]
                    e = rng.permutation(len(sd)); c2, t2 = e[:500], e[500:]
                    acc[f"{d}|sciq_calibrated"].append(risk(sd[t2], wd[t2], th))
                    acc[f"{d}|recalibrated"].append(risk(sd[t2], wd[t2], threshold(sd[c2], wd[c2], np.quantile(sd[c2], 1 - np.arange(0.05, 1.0001, 0.05)), a)))
            r["limit"][f"{k}|{a}"] = {m: dict(mean_error=float(np.mean([v[0] for v in V])), mean_answered=float(np.mean([v[1] for v in V])),
                                              over_limit=float(np.mean([v[0] > a for v in V])), error_5_95=[float(q) for q in np.percentile([v[0] for v in V], [5, 95])],
                                              answers_none=float(np.mean([v[1] == 0 for v in V]))) for m, V in acc.items() if V}
    res[tag] = r
json.dump(res, open(OUT, "w"), indent=1)
for tag, r in res.items():
    print("=====", tag, "layer", r["depth_layer"], "C", r["C"], "cv", round(r["cv_auroc"], 3))
    for d, v in r["data"].items():
        print(f"{d:9s} n={v['n']} acc={v['accuracy']:.3f}", {k: "%.3f [%.3f, %.3f]" % tuple(x) for k, x in v["auroc"].items()})
        print("          both-conf %.3f [%.3f, %.3f]" % tuple(v["both_minus_confidence"]), "| confident half: error %.3f (%d wrong)" % (v["confident_half"]["error"], v["confident_half"]["n_wrong"]),
              {k: "%.3f [%.3f, %.3f]" % tuple(x) for k, x in v["confident_half"]["auroc"].items()})
    for k, v in r["limit"].items():
        for m, x in v.items(): print(f"   {k:16s} {m:26s} error {x['mean_error']:.3f} answered {x['mean_answered']:.3f} over limit in {x['over_limit']:.1%} of splits")
