"""15-min core-temperature forecast on the public PROSPIE data (doi:10.17028/rd.lboro.26076577).
Usage: python prospie_test.py <Prospie dataset_open access V3.xlsx>"""
import sys, numpy as np, pandas as pd, openpyxl
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor as H, RandomForestRegressor as RF
from sklearn.linear_model import LinearRegression as LR, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

rows = list(openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)["Data"].iter_rows(values_only=True))
h0 = [str(x).strip() if x is not None else "" for x in rows[0]]
h1 = [str(x).strip() if x is not None else "" for x in rows[1]]
col = {(h1[i] or h0[i]): i for i in range(len(h0))}
first = 2 if str(rows[2][0]).strip().isdigit() else 3
skin = ["abdomen","calf","chest","foot","hand","head","lower arm","lower back","thigh","upper arm","upper back"]
names = dict(cond="Condition", time="Time", pid="Participant", hum="Humidity", ta="Temp", tc="Corerectal", hr="HR")
names.update({s: s for s in skin})
d = pd.DataFrame({k: [r[col[n]] for r in rows[first:]] for k, n in names.items()}).rename(columns={"lower arm": "arm"})
skin = ["arm" if s == "lower arm" else s for s in skin]
d = d[pd.to_numeric(d.pid, errors="coerce").notna()].copy()

def mins(t):
    if hasattr(t, "hour"): return t.hour * 60 + t.minute + t.second / 60
    if hasattr(t, "total_seconds"): return t.total_seconds() / 60
    try:
        a = str(t).split(":"); return int(a[0]) * 60 + int(a[1]) + float(a[2]) / 60
    except Exception:
        return np.nan

d["min"] = d.time.map(mins)
for c in d.columns.drop("time"):
    d[c] = pd.to_numeric(d[c], errors="coerce").replace(9999, np.nan)
limits = {"tc": (34, 41.5), "hr": (35, 220), "ta": (-5, 60), "hum": (1, 100), **{s: (15, 42) for s in skin}}
for c, (a, b) in limits.items():
    d.loc[~d[c].between(a, b), c] = np.nan
d["skin_mean"] = d[skin].mean(axis=1)
d = d.dropna(subset=["min", "pid", "cond"]); d["min"] = d["min"].round().astype(int)

parts = []
for k, ((p, c), t) in enumerate(d.groupby(["pid", "cond"])):
    t = t.set_index("min").reindex(range(t["min"].min(), t["min"].max() + 1))
    t["pid"] = p; t["trial"] = k; parts.append(t.reset_index())
D = pd.concat(parts, ignore_index=True); g = D.pid.to_numpy(); trial = D.trial.to_numpy()

def feats(cols):
    G = D.groupby("trial", sort=False); o = {}
    for c in cols:
        o[c] = D[c]
        for k in (5, 15):
            o[f"{c}_m{k}"] = G[c].transform(lambda s: s.rolling(k, min_periods=1).mean())
        o[f"{c}_d10"] = G[c].diff(10)
    return pd.DataFrame(o)

y = D.groupby("trial").tc.shift(-15); yv = y.to_numpy()
ok = (y.notna() & D.groupby("trial").hr.transform(lambda s: s.rolling(5, min_periods=1).count() > 0)).to_numpy().astype(bool)

def cv(X, make):
    out = np.full(len(D), np.nan); acc = np.zeros(ok.sum())
    Xo, yo, go = X[ok], y[ok], g[ok]; ids = np.unique(go)
    for p in range(2):
        perm = dict(zip(ids, np.random.default_rng(7 + p).permutation(len(ids))))
        gp = np.array([perm[i] for i in go])
        for a, b in GroupKFold(5).split(Xo, yo, gp):
            acc[b] += make().fit(Xo.iloc[a], yo.iloc[a]).predict(Xo.iloc[b]) / 2
    out[ok] = acc
    return out

gbt = lambda: H(max_iter=250, max_depth=5, learning_rate=0.06, early_stopping=False, random_state=7)
sets = {"hr": ["hr"], "arm": ["hr", "arm"], "arm_air": ["hr", "arm", "ta", "hum"], "mean_air": ["hr", "skin_mean", "ta", "hum"]}
X = {k: feats(v) for k, v in sets.items()}
P = {"training mean": cv(X["hr"][["hr"]].fillna(0) * 0, LR),
     "linear hr": cv(X["hr"].fillna(X["hr"].median()), LR)}
for k in sets:
    P["gbt " + k] = cv(X[k], gbt)
P["ridge"] = cv(X["arm_air"], lambda: make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))))
P["forest"] = cv(X["arm_air"].fillna(-1), lambda: RF(n_estimators=100, min_samples_leaf=5, max_features=0.4, n_jobs=-1, random_state=7))
b2, b1, b0, R, Q = -4.5714, 384.4286, -7887.1, 18.88**2, 0.022**2
ek = np.full(len(D), np.nan)
for k, i in D.groupby("trial", sort=False).indices.items():
    x, v = 37.1, 0.0
    for j in i:
        v += Q; h = D.hr.iat[j]
        if np.isfinite(h):
            c = 2 * b2 * x + b1; K = v * c / (c * c * v + R); x += K * (h - (b2 * x * x + b1 * x + b0)); v *= 1 - K * c
        ek[j] = x
P["ekf"] = np.where(ok, ek, np.nan)

def pw(p):
    return pd.Series((yv[ok] - p[ok]) ** 2).groupby(g[ok]).mean() ** 0.5

rng = np.random.default_rng(7)
for k, p in P.items():
    w = pw(p).to_numpy(); bs = [np.median(rng.choice(w, len(w))) for _ in range(2000)]
    print(f"{k:14s} RMSE {np.sqrt(np.mean((p[ok]-yv[ok])**2)):.3f} median {np.median(w):.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]")
print("rows", ok.sum(), "people", len(np.unique(g[ok])), "trials", len(np.unique(trial[ok])), "target rows", y.notna().sum())
a = pw(P["gbt arm_air"])
print("improved vs hr", int((a < pw(P["gbt hr"])).sum()))
for k in ["gbt hr", "linear hr", "training mean", "ekf", "ridge", "forest", "gbt arm"]:
    print("p vs", k, wilcoxon(a, pw(P[k]).loc[a.index]).pvalue)
for k in ["gbt hr", "gbt arm_air"]:
    al = pd.Series((P[k] >= 37.85).astype(float)).groupby(trial).transform(lambda s: s.rolling(3).sum()).to_numpy() == 3
    ev = yv >= 38; tp = (al & ev & ok).sum(); fn = (~al & ev & ok).sum(); fp = (al & ~ev & ok).sum()
    print(k, "sens", round(tp / (tp + fn), 3), "false-alarm ratio", round(fp / (tp + fp), 3))
