"""Synthetic heat-strain study. No human or hardware data are used.

Run:  python simulate_heat.py OUTDIR
Writes OUTDIR/results.json. Figures are drawn separately from that file.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED, N_WORKERS, T = 2026, 80, 240


def psat(t):
    """Saturation vapour pressure, kPa (Magnus form)."""
    return 0.6112 * np.exp(17.62 * t / (243.12 + t))


def simulate(seed=SEED, noise=1.0, n=N_WORKERS):
    """One 4-h shift per worker at 1-min steps.

    Physiology and sensor noise use separate random streams, so changing
    `noise` alters the sensors and leaves the physiology unchanged.
    """
    rg = np.random.default_rng(seed)
    rs = np.random.default_rng(seed + 10_000)
    frames = []
    for w in range(n):
        mass = np.clip(rg.normal(72, 9), 52, 100)
        height = np.clip(rg.normal(1.70, 0.07), 1.52, 1.90)
        bsa = 0.007184 * mass**0.425 * (100 * height) ** 0.725      # Du Bois
        acc = rg.random() < 0.6
        hr_rest, hr_max = rg.normal(68, 7), rg.normal(186, 8)
        hr_heat = rg.normal(14, 3) if acc else rg.normal(20, 4)     # bpm per degC
        gain = rg.lognormal(0, 0.18) * (1.15 if acc else 1.0)       # sweat gain
        drink = rg.uniform(0.25, 0.85)                              # fraction replaced
        na = max(12, rg.normal(35 if acc else 48, 9))               # sweat Na, mmol/L
        ta0, rh = rg.uniform(28, 40), rg.uniform(0.35, 0.80)
        tc = rg.normal(37.05, 0.15)
        # work bouts: rest first, then random intensity
        inten = []
        level = 0.15
        while len(inten) < T:
            inten += [level] * int(rg.integers(10, 31))
            level = rg.choice([0.15, 0.40, 0.65, 0.85])
        inten = np.array(inten[:T])
        c_area = 3490 * mass / bsa                                  # J m^-2 K^-1
        loss = intake = 0.0
        hr_work = inten[0]
        eda = 0.0
        rows = []
        for t in range(T):
            ta = ta0 + 3.0 * t / T + rg.normal(0, 0.15)
            pa = rh * psat(ta0)
            ieff = inten[t] * (1 - 0.65 * np.clip((tc - 38.2) / 0.8, 0, 1))  # self-pacing
            met = 60 + 220 * ieff
            deficit = max(0.0, loss - intake) / mass * 100          # % body mass
            tsk = 34.2 + 0.18 * (ta - 32) + 0.35 * (tc - 37)
            dry = 6.0 * (tsk - ta)
            drive = max(0.0, 260 * (tc - 36.85) + 20 * (tsk - 33.5) + 0.45 * (met - 60))
            e_dem = min(480.0, gain * drive) * max(0.6, 1 - 0.08 * deficit)  # W m^-2
            e_max = max(10.0, 52 * (psat(tsk) - pa))
            evap = min(e_dem, e_max)
            sweat_l_min = e_dem * bsa * 60 / 2.43e6                 # includes drip
            tc += (met - dry - evap) * 60 / c_area - 0.012 * (tc - 37.0)
            loss += sweat_l_min
            intake += drink * sweat_l_min
            hr_work += (ieff - hr_work) / 3.0
            hr = (hr_rest + 0.55 * (hr_max - hr_rest) * hr_work
                  + hr_heat * (tc - 37) + 2.0 * deficit)
            eda += (e_dem / 400 - eda) / 6.0
            rows.append((ta, inten[t], tc, tsk, hr, eda, sweat_l_min, loss,
                         deficit))
        a = np.array(rows).T
        ta, inten_, tc_, tsk, hr, eda_, sw, cum, dfc = a
        # ---- sensors ----
        moving = rs.random(T) < 0.04 * (1 + 2 * inten_)
        hr_s = (hr * (1 + noise * rs.normal(0, 0.02))
                + noise * rs.normal(0, 3, T) + noise * moving * rs.normal(0, 15, T))
        tsk_s = tsk + noise * (rs.normal(0, 0.5) + rs.normal(0, 0.25, T))
        eda_s = eda_ * rs.lognormal(0, 0.35 * noise) + noise * rs.normal(0, 0.12, T)
        bsa_gain = rs.lognormal(0, 0.20 * noise)                    # patch vs whole body
        drift = 1 + noise * rs.normal(0, 0.05) * np.arange(T) / T
        sw_s = np.maximum(0, sw * bsa_gain * drift * (1 + noise * rs.normal(0, 0.10, T)))
        na_s = na * rs.lognormal(0, 0.10 * noise) + noise * rs.normal(0, 3, T)
        sw_s[:20] = np.nan
        na_s[:20] = np.nan
        frames.append(pd.DataFrame(dict(
            worker=w, t=np.arange(T), tc=tc_ + rs.normal(0, 0.03, T),
            hr_true=hr, hr=hr_s, tsk=tsk_s,
            ta=ta + noise * rs.normal(0, 0.5, T),
            rh=100 * rh + noise * rs.normal(0, 3, T),
            act=inten_ + noise * rs.normal(0, 0.08, T),
            eda=eda_s, sweat=1000 * sw_s, na=na_s,
            sweat_true=1000 * sw, loss=cum, deficit=dfc, mass=mass, bsa=bsa,
            hr_rest=hr_rest, ta0=ta0, rh0=100 * rh, act_mean=inten_.mean())))
    return pd.concat(frames, ignore_index=True)


CHANNELS = {
    "HR": ["hr"],
    "thermal/ambient/motion": ["tsk", "ta", "rh", "act"],
    "EDA": ["eda"],
    "sweat": ["sweat", "na"],
}
SETS = {
    "HR": CHANNELS["HR"],
    "+thermal": CHANNELS["HR"] + CHANNELS["thermal/ambient/motion"],
    "+EDA": CHANNELS["HR"] + CHANNELS["thermal/ambient/motion"] + CHANNELS["EDA"],
    "full": [c for v in CHANNELS.values() for c in v],
}


def features(df, cols):
    """Causal features: current value, 5- and 15-min means, 10-min change."""
    g = df.groupby("worker", sort=False)
    out = {}
    for c in cols:
        out[c] = df[c]
        for k in (5, 15):
            out[f"{c}_m{k}"] = g[c].transform(lambda s: s.rolling(k, min_periods=1).mean())
        out[f"{c}_d10"] = g[c].diff(10)
    return pd.DataFrame(out)


def gbt():
    return HistGradientBoostingRegressor(max_iter=250, max_depth=5, learning_rate=0.06,
                                         early_stopping=False, random_state=SEED)


def target(df, horizon):
    return df.groupby("worker", sort=False)["tc"].shift(-horizon)


def cv_predict(X, y, groups, make, parts=2):
    """Out-of-fold predictions, five folds by worker, averaged over partitions."""
    ok = y.notna().to_numpy()
    total = np.full(len(y), np.nan)
    acc = np.zeros(ok.sum())
    Xo, yo, go = X[ok], y[ok], groups[ok]
    ids = np.unique(go)
    for p in range(parts):
        perm = dict(zip(ids, np.random.default_rng(SEED + p).permutation(len(ids))))
        gp = np.array([perm[g] for g in go])
        for tr, te in GroupKFold(5).split(Xo, yo, gp):
            acc[te] += make().fit(Xo.iloc[tr], yo.iloc[tr]).predict(Xo.iloc[te]) / parts
    total[ok] = acc
    return total


def per_worker_rmse(y, p, groups):
    ok = ~np.isnan(y) & ~np.isnan(p)
    return pd.Series((y[ok] - p[ok]) ** 2).groupby(groups[ok]).mean() ** 0.5


def rmse(y, p):
    ok = ~np.isnan(y) & ~np.isnan(p)
    return float(np.sqrt(np.mean((y[ok] - p[ok]) ** 2)))


def boot_ci(stat, ids, n=2000, seed=SEED):
    r = np.random.default_rng(seed)
    v = [stat(r.choice(ids, len(ids))) for _ in range(n)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def pooled_ci(y, p, g):
    ok = ~np.isnan(y) & ~np.isnan(p)
    mse = pd.Series((y[ok] - p[ok]) ** 2).groupby(g[ok]).mean()
    return boot_ci(lambda i: np.sqrt(mse.loc[i].mean()), mse.index.to_numpy())


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ekf_buller(hr, groups):
    """Heart-rate-only extended Kalman filter, published coefficients."""
    b2, b1, b0, var_obs, var_step = -4.5714, 384.4286, -7887.1, 18.88**2, 0.022**2
    out = np.empty(len(hr))
    last = None
    for i, (h, w) in enumerate(zip(hr, groups)):
        if w != last:
            ct, v, last = 37.1, 0.0, w
        v += var_step
        c = 2 * b2 * ct + b1
        k = v * c / (c * c * v + var_obs)
        ct += k * (h - (b2 * ct * ct + b1 * ct + b0))
        v *= 1 - k * c
        out[i] = ct
    return out


# ---------------- experiments ----------------
def split_experiment(df, windows=(1, 5, 15, 30, 60), repeats=10):
    """Record-wise versus worker-wise 80:20 splits, random forest."""
    cols = SETS["full"]
    mpsi = (5 * (df.tc - 36.8) / (39.5 - 36.8)
            + 5 * (df.hr_true - df.hr_rest) / (180 - df.hr_rest))
    g = df.worker.to_numpy()
    out = {}
    for name, y0, windows_ in (("mPSI", mpsi, windows), ("Tc", df.tc, windows)):
        for w in windows_:
            roll = lambda s: s.groupby(df.worker).transform(
                lambda v: v.rolling(w, min_periods=w).mean())
            X = pd.DataFrame({c: roll(df[c]) for c in cols})
            y = roll(y0)
            ok = y.notna().to_numpy()
            Xo, yo, go = X[ok].fillna(-1), y[ok].to_numpy(), g[ok]
            res = {"record": [], "worker": []}
            for r in range(repeats):
                idx = np.arange(len(yo))
                splits = {
                    "record": train_test_split(idx, test_size=0.2, random_state=r),
                    "worker": next(GroupShuffleSplit(1, test_size=0.2, random_state=r)
                                   .split(idx, groups=go)),
                }
                for k, (tr, te) in splits.items():
                    m = RandomForestRegressor(n_estimators=60, min_samples_leaf=3,
                                              max_features=0.5, max_samples=0.6,
                                              n_jobs=-1, random_state=r)
                    e = yo[te] - m.fit(Xo.iloc[tr], yo[tr]).predict(Xo.iloc[te])
                    res[k].append((1 - np.sum(e**2) / np.sum((yo[te] - yo[te].mean())**2),
                                   np.sqrt(np.mean(e**2))))
            out[f"{name}_{w}"] = {
                k: {"r2": float(np.mean([a for a, _ in v])),
                    "r2_sd": float(np.std([a for a, _ in v], ddof=1)),
                    "rmse": float(np.mean([b for _, b in v]))} for k, v in res.items()}
            d = np.array([a for a, _ in res["record"]]) - np.array([a for a, _ in res["worker"]])
            out[f"{name}_{w}"]["p_wilcoxon"] = float(wilcoxon(d).pvalue)
    return out


def alerts(df, pred, thr, event=38.0, hold=3, horizon=15):
    """Minute-level and worker-level alert measures, per worker counts."""
    y = target(df, horizon).to_numpy()
    rows = []
    for w, idx in df.groupby("worker", sort=False).indices.items():
        yy, pp, tc = y[idx], pred[idx], df.tc.to_numpy()[idx]
        above = pd.Series(pp >= thr).rolling(hold).sum().to_numpy() == hold
        ok = ~np.isnan(yy)
        ev = yy >= event
        tp = int(np.sum(above & ev & ok))
        fp = int(np.sum(above & ~ev & ok))
        fn = int(np.sum(~above & ev & ok))
        # first true crossing of the current temperature, held for `hold` minutes
        crossed = pd.Series(tc >= event).rolling(hold).sum().to_numpy() == hold
        lead = np.nan
        first = int(np.argmax(crossed)) - hold + 1 if crossed.any() else None
        if first is not None:
            before = np.where(above[:first])[0]
            if len(before):
                lead = float(first - before[0])
        rows.append((w, tp, fp, fn, int(ok.sum()), first is not None, lead))
    return pd.DataFrame(rows, columns="w tp fp fn n crossed lead".split()).set_index("w")


def alert_summary(a):
    def sens(i):
        s = a.loc[i]
        return s.tp.sum() / (s.tp.sum() + s.fn.sum())

    def far(i):
        s = a.loc[i]
        return s.fp.sum() / max(1, s.tp.sum() + s.fp.sum())

    ids = a.index.to_numpy()
    lead = a[a.crossed].lead.dropna()
    return dict(
        sensitivity=float(sens(ids)), sens_ci=boot_ci(sens, ids, 1000),
        false_alarm_ratio=float(far(ids)), far_ci=boot_ci(far, ids, 1000),
        false_min_per_h=float(60 * a.fp.sum() / a.n.sum()),
        crossed=int(a.crossed.sum()), warned_before=int(len(lead)),
        lead_median=float(lead.median()),
        lead_iqr=[float(lead.quantile(0.25)), float(lead.quantile(0.75))])


def hydration(df):
    """Shift sweat loss (L): population model, raw patch, weigh-in calibrated patch."""
    g = df.groupby("worker", sort=False)
    meta = g[["mass", "bsa", "ta0", "rh0", "act_mean"]].first()
    truth = g.loss.last()
    # the first 20 min return nothing: fill with the worker's next 20 min
    raw = g.sweat.apply(lambda s: (s.iloc[20:].sum() + s.iloc[20:40].mean() * 20) / 1000)
    pop = pd.Series(np.nan, index=truth.index)
    for tr, te in GroupKFold(5).split(meta, truth, truth.index):
        pop.iloc[te] = LinearRegression().fit(meta.iloc[tr], truth.iloc[tr]).predict(meta.iloc[te])
    # one calibration weigh-in after the first 90 min (scale error 0.05 kg per weighing)
    r = np.random.default_rng(SEED + 5)
    ref = g.loss.apply(lambda s: s.iloc[89] - s.iloc[19]) + r.normal(0, 0.05 * np.sqrt(2), len(truth))
    obs = g.sweat.apply(lambda s: s.iloc[20:90].sum() / 1000)
    ratio = ref / obs
    out = {}
    est = {"population model": pop, "patch, uncalibrated": raw}
    n_obs = 1.0
    for kappa in (0.0, 0.25, 1.0):
        factor = (n_obs * ratio + kappa * 1.0) / (n_obs + kappa)
        est[f"patch, weigh-in, kappa={kappa:g}"] = raw * factor
    for name, e in est.items():
        d = (e - truth).to_numpy()
        out[name] = dict(
            mae=float(np.mean(np.abs(d))), bias=float(d.mean()),
            loa=[float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
            mae_ci=boot_ci(lambda i: np.mean(np.abs(d[i])), np.arange(len(d))),
            within_pct1=float(np.mean(np.abs(d) <= 0.01 * meta.mass.to_numpy())),
            errors=[float(v) for v in d])
    base = np.abs(est["population model"] - truth)
    pv = [wilcoxon(np.abs(e - truth), base).pvalue for k, e in est.items() if k != "population model"]
    for k, p in zip([k for k in est if k != "population model"], holm(np.array(pv))):
        out[k]["p_vs_population_holm"] = float(p)
    out["true_loss_mean"] = float(truth.mean())
    return out


def main(outdir):
    res = {}
    df = simulate()
    g = df.worker.to_numpy()
    peak = df.groupby("worker").tc.max()
    res["cohort"] = dict(
        records=len(df), peak_mean=float(peak.mean()), peak_sd=float(peak.std()),
        peak_max=float(peak.max()), frac38=float((peak >= 38).mean()),
        loss_mean=float(df.groupby("worker").loss.last().mean()),
        deficit_peak_mean=float(df.groupby("worker").deficit.max().mean()),
        hr_mean=float(df.hr.mean()), hr_p99=float(df.hr.quantile(0.99)))
    print(res["cohort"], flush=True)

    res["split"] = split_experiment(df)
    print("split done", flush=True)

    y = target(df, 15)
    yv = y.to_numpy()
    X = {k: features(df, v) for k, v in SETS.items()}
    preds = {}
    preds["mean only"] = cv_predict(X["HR"][["hr"]] * 0, y, g, LinearRegression)
    preds["HR, linear"] = cv_predict(X["HR"].fillna(0), y, g, LinearRegression)
    for k in SETS:
        preds[k] = cv_predict(X[k], y, g, gbt)
    ridge = lambda: make_pipeline(SimpleImputer(), StandardScaler(),
                                  RidgeCV(alphas=np.logspace(-3, 3, 13)))
    preds["full, ridge"] = cv_predict(X["full"], y, g, ridge)
    preds["full, random forest"] = cv_predict(
        X["full"].fillna(-1), y, g,
        lambda: RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                      max_features=0.4, n_jobs=-1, random_state=SEED))
    ek = ekf_buller(df.hr.to_numpy(), g)
    preds["EKF (Buller), held"] = np.where(y.notna(), ek, np.nan)
    ids = np.unique(g)
    res["forecast"] = {}
    for k, p in preds.items():
        pw = per_worker_rmse(yv, p, g)
        res["forecast"][k] = dict(rmse=rmse(yv, p), ci=pooled_ci(yv, p, g),
                                  median_worker=float(pw.median()))
    pairs = [("mean only", "HR"), ("HR", "+thermal"), ("+thermal", "+EDA"),
             ("+EDA", "full"), ("full, ridge", "full"), ("full, random forest", "full"),
             ("EKF (Buller), held", "HR")]
    raw_p, rows = [], []
    for a, b in pairs:
        d = per_worker_rmse(yv, preds[a], g) - per_worker_rmse(yv, preds[b], g)
        raw_p.append(wilcoxon(d).pvalue)
        rows.append(dict(a=a, b=b, median_diff=float(d.median()),
                         ci=boot_ci(lambda i, d=d: np.median(d.loc[i]), ids),
                         b_better=int((d > 0).sum())))
    for r, p in zip(rows, holm(np.array(raw_p))):
        r["p_holm"] = float(p)
    res["tests"] = rows

    # agreement of the full forecast (repeated measures: per-worker bias + pooled limits)
    e = pd.Series(preds["full"] - yv)
    ok = e.notna()
    bias = float(e[ok].mean())
    wm = e[ok].groupby(g[ok]).mean()
    within = float(e[ok].groupby(g[ok]).var().mean())
    sd_total = float(np.sqrt(wm.var(ddof=1) + within))
    res["bland_altman"] = dict(bias=bias, loa=[bias - 1.96 * sd_total, bias + 1.96 * sd_total],
                               sd_between=float(wm.std()), sd_within=float(np.sqrt(within)))
    res["ba_points"] = dict(
        mean=((preds["full"][ok] + yv[ok]) / 2).round(3).tolist(),
        diff=e[ok].round(3).tolist())
    print("forecast done", flush=True)

    res["horizon"] = {}
    for h in (5, 10, 15, 20, 30):
        yh = target(df, h)
        res["horizon"][h] = {}
        for k in ("HR", "full"):
            p = preds[k] if h == 15 else cv_predict(X[k], yh, g, gbt, parts=1)
            res["horizon"][h][k] = dict(rmse=rmse(yh.to_numpy(), p),
                                        ci=pooled_ci(yh.to_numpy(), p, g))

    res["alerts"] = {k: alert_summary(alerts(df, preds[k], 37.85)) for k in ("HR", "full")}
    res["pr"] = {}
    for k in ("HR", "full"):
        curve = []
        for thr in np.arange(37.4, 38.31, 0.05):
            a = alerts(df, preds[k], thr)
            tp, fp, fn = a.tp.sum(), a.fp.sum(), a.fn.sum()
            curve.append([float(thr), float(tp / (tp + fn)), float(tp / max(1, tp + fp))])
        res["pr"][k] = curve
    print("alerts done", flush=True)

    res["hydration"] = hydration(df)

    # robustness: sensor noise (train at 1x, test at kx) and channel loss
    clean = simulate(n=60, seed=SEED + 1)
    models = {k: gbt().fit(X[k][y.notna()], y[y.notna()]) for k in ("HR", "full")}
    res["noise"] = {}
    for k_noise in (0.5, 1.0, 1.5, 2.0, 3.0):
        d2 = clean if k_noise == 1.0 else simulate(n=60, seed=SEED + 1, noise=k_noise)
        y2 = target(d2, 15).to_numpy()
        res["noise"][k_noise] = {
            k: rmse(y2, m.predict(features(d2, SETS[k]))) for k, m in models.items()}
    X2 = features(clean, SETS["full"])
    y2 = target(clean, 15).to_numpy()
    res["loss_of_channel"] = {"none": rmse(y2, models["full"].predict(X2))}
    for name, cols in CHANNELS.items():
        Xb = X2.copy()
        for c in Xb.columns:
            if c.split("_")[0] in cols:
                Xb[c] = np.nan
        res["loss_of_channel"][name] = rmse(y2, models["full"].predict(Xb))
    # permutation importance on the unseen 60 workers, whole channel permuted
    r = np.random.default_rng(SEED + 9)
    res["importance"] = {}
    for name, cols in CHANNELS.items():
        vals = []
        for _ in range(5):
            Xp = X2.copy()
            sel = [c for c in Xp.columns if c.split("_")[0] in cols]
            Xp[sel] = Xp[sel].to_numpy()[r.permutation(len(Xp))]
            vals.append(rmse(y2, models["full"].predict(Xp)) - res["loss_of_channel"]["none"])
        res["importance"][name] = float(np.mean(vals))

    # personalisation: subtract each worker's first-10-min baseline from HR and skin temperature
    dp = df.copy()
    for c in ("hr", "tsk"):
        base = df[df.t < 10].groupby("worker")[c].mean()
        dp[c] = df[c] - df.worker.map(base)
    Xp = pd.concat([X["full"], features(dp, ["hr", "tsk"]).add_prefix("rel_")], axis=1)
    pp = cv_predict(Xp, y, g, gbt)
    d = per_worker_rmse(yv, preds["full"], g) - per_worker_rmse(yv, pp, g)
    res["personal"] = dict(rmse=rmse(yv, pp), ci=pooled_ci(yv, pp, g),
                           p=float(wilcoxon(d).pvalue), median_diff=float(d.median()))
    print("robustness done", flush=True)

    # repeat the main ablation on independent simulated cohorts
    res["seeds"] = {k: [res["forecast"][k]["rmse"]] for k in SETS}
    for s in range(1, 5):
        d3 = simulate(seed=SEED + 100 * s)
        y3 = target(d3, 15)
        for k, cols in SETS.items():
            p = cv_predict(features(d3, cols), y3, d3.worker.to_numpy(), gbt, parts=1)
            res["seeds"][k].append(rmse(y3.to_numpy(), p))
    with open(f"{outdir}/results.json", "w") as fh:
        json.dump(res, fh)
    print("written", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
