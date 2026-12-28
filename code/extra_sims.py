"""Additional synthetic scenarios: new weather, missing sensors, alert threshold, calibration.

Run:  python extra_sims.py OUTDIR   (simulate_heat.py must be beside this file)
"""
import os
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = open(os.path.join(HERE, "simulate_heat.py")).read()


def variant(name, *swaps):
    """Copy of the main simulator with the listed exact text replacements."""
    src = SOURCE
    for old, new in swaps:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


HEAD = "def simulate(seed=SEED, noise=1.0, n=N_WORKERS):"
S = variant("sim_w", (HEAD, "def simulate(seed=SEED, noise=1.0, n=N_WORKERS, ta_rng=(28, 40), rh_rng=(0.35, 0.80)):"),
            ("ta0, rh = rg.uniform(28, 40), rg.uniform(0.35, 0.80)", "ta0, rh = rg.uniform(*ta_rng), rg.uniform(*rh_rng)"))
FULL = S.SETS["full"]


def data(sim, seed=None, **kw):
    d = sim.simulate(**kw) if seed is None else sim.simulate(seed=seed, **kw)
    return d, sim.target(d, 15)


def fit(X, y):
    return S.gbt().fit(X[y.notna()], y[y.notna()])


def score(d, y, p):
    a = S.alerts(d, p, 37.85)
    tp, fp, fn = a.tp.sum(), a.fp.sum(), a.fn.sum()
    return dict(rmse=S.rmse(y.to_numpy(), p), sens=tp / (tp + fn), far=fp / max(1, tp + fp),
                event_frac=float((y[y.notna()] >= 38).mean()))


def weather():
    mild_kw = dict(ta_rng=(28, 34), rh_rng=(0.35, 0.60))
    hot_kw = dict(ta_rng=(34, 40), rh_rng=(0.60, 0.80))
    rows = []
    for r in range(5):
        s = S.SEED + 1000 * (r + 1)
        mild, hot = data(S, s, n=80, **mild_kw), data(S, s + 1, n=80, **hot_kw)
        tests = {"mild": data(S, s + 2, n=80, **mild_kw), "hot": data(S, s + 3, n=80, **hot_kw)}
        for k in ("HR", "full"):
            cols = S.SETS[k]
            m = {n: fit(S.features(d, cols), y) for n, (d, y) in (("mild", mild), ("hot", hot))}
            for tr, te in (("mild", "mild"), ("mild", "hot"), ("hot", "hot")):
                d, y = tests[te]
                rows.append(dict(rep=r, inputs=k, train=tr, test=te, **score(d, y, m[tr].predict(S.features(d, cols)))))
    return pd.DataFrame(rows)


def drop(X, group):
    X = X.copy()
    X[[c for c in X.columns if c.split("_")[0] in S.CHANNELS[group]]] = np.nan
    return X


def missing():
    rows, groups = [], list(S.CHANNELS)
    for r in range(5):
        s = S.SEED + 1000 * (r + 1)
        tr, ytr = data(S, s + 4, n=80)
        te, yte = data(S, s + 5, n=60)
        X, Xt = S.features(tr, FULL), S.features(te, FULL)
        plain = fit(X, ytr)
        aug = fit(pd.concat([X] + [drop(X, g) for g in groups], ignore_index=True),
                  pd.concat([ytr] * 5, ignore_index=True))
        for g in ["none"] + groups:
            Xg = Xt if g == "none" else drop(Xt, g)
            for name, m in (("normal", plain), ("dropout", aug)):
                rows.append(dict(rep=r, missing=g, model=name, **score(te, yte, m.predict(Xg))))
    return pd.DataFrame(rows)


def threshold():
    d, y = data(S)
    pred = S.cv_predict(S.features(d, FULL), y, d.worker.to_numpy(), S.gbt)
    rows = []
    for thr in (37.60, 37.70, 37.80, 37.85, 37.90, 38.00, 38.10):
        s = S.alert_summary(S.alerts(d, pred, thr))
        rows.append(dict(threshold=thr, sensitivity=s["sensitivity"], false_alarm_ratio=s["false_alarm_ratio"],
                         false_min_per_h=s["false_min_per_h"], warned=s["warned_before"],
                         crossed=s["crossed"], lead_median=s["lead_median"]))
    return pd.DataFrame(rows)


def calibration():
    # worker traits come from their own stream so that one cohort can work several shifts
    a0 = SOURCE.index("        mass = np.clip(rg.normal(72, 9)")
    a1 = SOURCE.index("        ta0, rh = rg.uniform(28, 40)")
    block = SOURCE[a0:a1]
    P = variant("sim_c", (HEAD, "def simulate(seed=SEED, noise=1.0, n=N_WORKERS, person_seed=0):"),
                ("    frames = []\n", "    frames = []\n    rp = np.random.default_rng(person_seed)\n"),
                (block, block.replace("rg.", "rp.")))
    base, yb = data(P, person_seed=1)
    models = {k: P.gbt().fit(P.features(base, P.SETS[k])[yb.notna()], yb[yb.notna()]) for k in ("HR", "full")}
    rows = []
    for rep in range(5):
        shifts = {i: P.simulate(seed=20000 + 1000 * rep + i, person_seed=500 + rep) for i in range(9)}
        for k, m in models.items():
            res = {i: (P.target(d, 15).to_numpy(), m.predict(P.features(d, P.SETS[k]))) for i, d in shifts.items()}
            err = pd.DataFrame({i: pd.Series(res[i][0] - res[i][1]).groupby(shifts[i].worker).mean() for i in range(8)})
            te, (y, p) = shifts[8], res[8]
            for n in (0, 1, 2, 4, 8):
                off = 0 if n == 0 else te.worker.map(err[list(range(n))].mean(axis=1) * n / (n + 1.0)).to_numpy()
                rows.append(dict(rep=rep, inputs=k, shifts=n, rmse=P.rmse(y, p + off)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    W, M, T, C = weather(), missing(), threshold(), calibration()
    for name, t in (("weather", W), ("missing", M), ("threshold", T), ("calibration", C)):
        t.to_csv(os.path.join(out, f"extra_{name}.csv"), index=False)
    print(W.groupby(["inputs", "train", "test"])[["rmse", "sens", "far", "event_frac"]].mean().round(3).to_string())
    print(M.groupby(["missing", "model"])[["rmse", "sens", "far"]].mean().round(3).to_string())
    print(T.round(3).to_string(index=False))
    print(C.groupby(["inputs", "shifts"]).rmse.agg(["mean", "std"]).round(3).to_string())
