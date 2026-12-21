#!/usr/bin/env python3
"""Single numbers used in the text, each with its interval, P value and number of tests. Run build_paper_data.py and build_endings.py first. Writes out/audit_numbers.csv (name, value, lower, upper, P, number of tests).
A scorer rejections, with the car standing still counted apart   B does more stepping in bring more gain: Sol orchestration   C how many of the frames where the controller steers along the route may be standing still
D the 23 blocked routes: how many collided, how they ended   F the scores of the other systems on the test of Figure 12   G HUGSIM gains by data source; difference between the gains in the two simulators
H how long a whole exam takes, and how long the model thought   I before and after the version change   J tests solved in one of the two modes only   K decimals in figure captions   L the five systems together on B2D   M the agents' own variation (approximate reruns)
N the 96 intervals of the test types. What the scorer reviewed on the blocked routes: see build_blocked.py."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE.parent / "out", HERE.parent
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
SEED, B = 0, 10_000
T = pd.read_csv(OUT / "tests.csv", dtype={"route": str}); T["type"] = T.group.where(T.benchmark == "b2d", T["mode"])
TT = T.set_index(["benchmark", "route"]).sort_index()
L = pd.read_csv(OUT / "tests_long.csv", dtype={"route": str}, low_memory=False)
W = L.pivot(index=["benchmark", "route"], columns="arm", values="score").sort_index()
S = L.pivot(index=["benchmark", "route"], columns="arm", values="solved").sort_index()
W["drivor_mean"] = pd.concat([W.loc[["b2d"]][[f"drivor_{x}" for x in "abcde"]].mean(axis=1), W.loc[["hugsim"]][[f"drivor_{x}" for x in "abd"]].mean(axis=1)])
FIVE = {"critic_sol": "drivor_a", "critic_opus": "drivor_a", "critic_deepseek": "drivor_b", "engineer_sol": "drivor_e", "engineer_opus": "drivor_e"}
BLOCK = ["Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays"]
blocked = TT.loc["b2d"].index[TT.loc["b2d"].scenario_family.isin(BLOCK)]
assert len(blocked) == 23
rows = []


def put(name, value, ci=(np.nan, np.nan), p=np.nan, n=np.nan):
    rows.append(dict(name=name, value=float(value), lo=ci[0], hi=ci[1], p=p, n=n))
    print(f"{name:58s} {value:9.3f}" + (f"  [{ci[0]:.3f}, {ci[1]:.3f}]" if np.isfinite(ci[0]) else "") + (f"  P={p:.5f}" if np.isfinite(p) else "") + (f"  n={n}" if np.isfinite(n) else ""))


def rho(x, y):
    return np.corrcoef(pd.Series(np.asarray(x)).rank(), pd.Series(np.asarray(y)).rank())[0, 1]


def rho_ci(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [rho(x[i], y[i]) for i in np.random.default_rng(SEED).integers(0, len(x), (B, len(x)))]
    return np.nanpercentile(b, [2.5, 97.5])


def mean_ci(d, groups=None):
    d, rng = np.asarray(d, float), np.random.default_rng(SEED)
    if groups is None:
        m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    else:
        g = pd.Series(d).groupby(np.asarray(groups)); s, k = g.sum().to_numpy(), g.size().to_numpy()
        i = rng.integers(0, len(s), (B, len(s))); m = s[i].sum(1) / k[i].sum(1)
    return np.percentile(m, [2.5, 97.5])


def flip(d, draws=1_000_000):
    d = np.asarray(d, float); nz, n, obs = d[np.abs(d) > 1e-9], len(d), abs(d.mean()); rng, k, done = np.random.default_rng(SEED), 0, 0
    while done < draws:
        m = min(20_000, draws - done); k += int((np.abs((rng.integers(0, 2, (m, len(nz)), dtype=np.int8) * 2 - 1) @ nz) / n >= obs - 1e-12).sum()); done += m
    return (k + 1) / (draws + 1)


print("\n== A scorer rejections: car standing and car moving")
d = pd.read_csv(ROOT / "inputs/h2/decisions.csv", dtype={"route": str}); d = d[d.arm == "deepseek_high"].copy()
d["rej"], d["stand"] = 100.0 * (1 - d.accepted), d.speed_mps < .1
for b, q in d.groupby("benchmark"):
    put(f"A {b} share of reviews while standing", 100 * q.stand.mean(), n=len(q)); put(f"A {b} rejected while standing", q[q.stand].rej.mean()); put(f"A {b} rejected while moving", q[~q.stand].rej.mean())
    y = W.loc[b].drivor_mean
    for lim in (.1, .5, 1.0):
        x = q[q.speed_mps >= lim].groupby("route").rej.mean(); put(f"A {b} rejection share while moving (>={lim}) vs DrivoR score", rho(x, y.reindex(x.index)), rho_ci(x, y.reindex(x.index)), n=len(x))
    x = q.groupby("route").rej.mean(); put(f"A {b} rejection share of all reviews vs DrivoR score", rho(x, y.reindex(x.index)), rho_ci(x, y.reindex(x.index)), n=len(x))
    st = q.groupby("route").stand.mean(); put(f"A {b} share of reviews while standing vs DrivoR score", rho(st, y.reindex(st.index)), rho_ci(st, y.reindex(st.index)), n=len(st))
    x = q[~q.stand].groupby("route").rej.mean()
    for nm, k in (("on tests where DrivoR scores <20", y.reindex(x.index) < 20), ("on tests where DrivoR scores >=90", y.reindex(x.index) >= 90)):
        put(f"A {b} rejected while moving {nm}", x[k.to_numpy()].mean(), n=int(k.sum()))

print("\n== B stepping in and gain: Sol orchestration")
s = pd.read_csv(ROOT / "inputs/h3/leg_log_stats.csv", dtype={"route": str})
s = s[(s.arm == "harness")].assign(benchmark=lambda x: x.benchmark.str.lower()).set_index(["round", "benchmark", "route"]).sort_index()
for b in ("b2d", "hugsim"):
    g = s.loc[("gpt_medium", b)]; y = W.loc[b].drivor_mean.reindex(g.index); gain = (W.engineer_sol - W.drivor_e).loc[b].reindex(g.index)
    off = 100 * (1 - g.native_outputs / g.steps); own = 100 * (1 - (g.native_outputs + g.hold_outputs) / g.steps); hold = 100 * g.hold_outputs / g.steps
    put(f"B {b} share of steps off the DrivoR plan vs DrivoR score", rho(off, y), rho_ci(off, y)); put(f"B {b} same without stops", rho(own, y), rho_ci(own, y)); put(f"B {b} stops only", rho(hold, y), rho_ci(hold, y))
    put(f"B {b} share of steps vs gain", rho(off, gain), rho_ci(off, gain)); k = off > 0
    put(f"B {b} tests stepped in", k.sum()); put(f"B {b} mean gain on tests stepped in", gain[k].mean(), mean_ci(gain[k])); put(f"B {b} mean gain on tests not stepped in", gain[~k].mean()); put(f"B {b} tests not stepped in with exactly the same score", (gain[~k].abs() < 1e-6).sum())
    put(f"B {b} share vs gain on tests stepped in", rho(off[k], gain[k]), rho_ci(off[k], gain[k]), n=int(k.sum()))
    for nm, j in (("<=10%", (off > 0) & (off <= 10)), ("10-50%", (off > 10) & (off <= 50)), (">50%", off > 50)):
        put(f"B {b} mean gain on tests stepped in on {nm} of steps", gain[j].mean(), mean_ci(gain[j]), n=int(j.sum()))
q = s.loc["opus_medium"]; put("B Opus orchestration: steps that execute the DrivoR plan unchanged", q.native_outputs.sum(), n=int(q.steps.sum()))
# scorer: share of replaced plans and gain, only tests with a replacement
for b in ("b2d", "hugsim"):
    x = d[d.benchmark == b].groupby("route").replaced.mean() * 100; gain = (W.critic_deepseek - W.drivor_b).loc[b].reindex(x.index); rej = d[d.benchmark == b].groupby("route").rej.mean(); k = rej > 0
    put(f"B {b} tests with a scorer rejection", k.sum()); put(f"B {b} scorer rejection share vs gain", rho(rej, gain), rho_ci(rej, gain)); put(f"B {b} same on tests with a rejection only", rho(rej[k], gain[k]), rho_ci(rej[k], gain[k]), n=int(k.sum())); put(f"B {b} mean gain on tests without a rejection", gain[~k].mean() if (~k).any() else np.nan)

print("\n== C controller: frames steering along the route, and how many of them may be braking frames in the worst case")
m = pd.read_csv(ROOT / "inputs/h1/main_b2d.csv", dtype={"route": str}); m["blk"] = m.route.isin(blocked)
for k, q in m.groupby("model"):
    for nm, z in (("blocked routes", q[q.blk]), ("other routes", q[~q.blk])):
        N, t, br = z.sim_steps.sum(), z.target_point_frames.sum(), z.braked_frames.sum()
        put(f"C {k} {nm}: steering along the route", 100 * t / N); put(f"C {k} {nm}: braking frames", 100 * br / N); put(f"C {k} {nm}: steering along the route among frames without braking (lower bound)", 100 * max(0, t - br) / (N - br)); put(f"C {k} {nm}: same (upper bound)", 100 * min(1, t / (N - br)))
    z = q.dropna(subset=["target_point_frames", "sim_steps"]); z = z[z.sim_steps > 0]; put(f"C {k} rank correlation of the two shares over routes", rho(z.target_point_frames / z.sim_steps, z.braked_frames / z.sim_steps), n=len(z))

print("\n== D the 23 blocked routes")
b2 = pd.read_csv(ROOT / "inputs/h2/b2d_runs.csv", dtype={"route": str}); b3 = pd.read_csv(ROOT / "inputs/h3/b2d_runs.csv", dtype={"route": str})
C = ["collisions_vehicle", "collisions_layout"]
for k, q in m[m.blk].groupby("model"):
    put(f"D Direct Control {k} routes with a collision", (q[C].fillna(0) > 0).any(axis=1).sum(), n=len(q)); put(f"D Direct Control {k} routes hitting a vehicle", (q.collisions_vehicle.fillna(0) > 0).sum()); put(f"D Direct Control {k} routes hitting a static object", (q.collisions_layout.fillna(0) > 0).sum()); print("      ", q.termination.value_counts().to_dict())
for k, q in b2[b2.route.isin(blocked)].groupby("arm"):
    put(f"D {k} routes with a collision", (q[C].fillna(0) > 0).any(axis=1).sum(), n=len(q))
for (c, a), q in b3[b3.route.isin(blocked)].groupby(["condition", "arm"]):
    if q.collisions_vehicle.notna().any():
        put(f"D {c} {a} routes with a collision", (q[C].fillna(0) > 0).any(axis=1).sum(), n=len(q))

print("\n== F the test of Figure 12")
print(W.loc[("hugsim", "scene-102751446607-hard-01")].round(1).to_string())
g = s.xs("scene-102751446607-hard-01", level="route"); print(g[["steps", "native_outputs", "speed_outputs", "hold_outputs", "skills", "online_calls"]].to_string())

print("\n== G data sources; gains in the two simulators")
ds = TT.loc["hugsim"]["dataset"] if "dataset" in TT else None
five = pd.concat([(W[a] - W[r]).rename(a) for a, r in FIVE.items()], axis=1)
h = five.loc["hugsim"]; col = ds if ds is not None else TT.loc["hugsim"].iloc[:, 0]
for k in col.unique():
    i = col.index[col == k]; x = h.loc[i].mean(axis=1); cl = TT.loc["hugsim"].cluster.reindex(i)
    put(f"G HUGSIM {k} mean gain of the five systems", x.mean(), mean_ci(x, cl), n=len(i)); put(f"G HUGSIM {k} DrivoR score", W.loc["hugsim"].drivor_mean.reindex(i).mean(), n=cl.nunique())
for a in [*FIVE, "all five"]:
    x = (five.mean(axis=1) if a == "all five" else five[a]); hh, bb = x.loc["hugsim"], x.loc["b2d"]
    rng = np.random.default_rng(SEED); g_ = pd.Series(hh.to_numpy()).groupby(TT.loc["hugsim"].cluster.reindex(hh.index).to_numpy()); ss, kk = g_.sum().to_numpy(), g_.size().to_numpy()
    i = rng.integers(0, len(ss), (B, len(ss))); mh = ss[i].sum(1) / kk[i].sum(1); mb = bb.to_numpy()[rng.integers(0, len(bb), (B, len(bb)))].mean(1)
    put(f"G gain difference (HUGSIM minus B2D) {a}", hh.mean() - bb.mean(), np.percentile(mh - mb, [2.5, 97.5]))

print("\n== H how long the models thought in total")
mh = pd.read_csv(ROOT / "inputs/h1/main_hugsim.csv", dtype={"route": str})
for k in ("Sol", "Opus", "DeepSeek"):
    q, r = m[m.model == k], mh[mh.model == k]; put(f"H Direct Control {k} hours in total", (q.wall_s.sum() + r.wall_s.sum()) / 3600); put(f"H Direct Control {k} model hours", (q.latency_total_s.sum() + r.latency_total_s.sum()) / 3600, n=200 - int(q.latency_total_s.isna().sum() + r.latency_total_s.isna().sum()))
b3h = pd.read_csv(ROOT / "inputs/h3/hugsim_runs.csv", dtype={"route": str})
for k, c, a in (("Sol orchestration", "gpt_medium", "harness"), ("Opus orchestration", "opus_medium", "harness"), ("DrivoR alone (same protocol)", "opus_medium", "native")):
    q, r = b3[(b3.condition == c) & (b3.arm == a)], b3h[(b3h.condition == c) & (b3h.arm == a)]; assert len(q) == len(r) == 100
    put(f"H {k} hours in total", (q.worker_total_s.sum() + r.worker_total_s.sum()) / 3600); put(f"H {k} model hours", (q.dispatch_total_s.sum() + r.dispatch_total_s.sum()) / 3600)

print("\n== I version change")
for b in ("b2d", "hugsim"):
    x = (W.critic_deepseek - W.driver_deepseek).loc[b]; put(f"I {b} DeepSeek difference between the two modes", x.mean(), mean_ci(x))

print("\n== J tests solved by each")
for k in ("sol", "opus", "deepseek"):
    a, c = S[f"driver_{k}"] > 0, S[f"critic_{k}"] > 0; put(f"J {k} solved in both", (a & c).sum()); put(f"J {k} only in Direct Control", (a & ~c).sum()); put(f"J {k} only in Reward Scoring", (~a & c).sum())
D = {x: S[f"drivor_{x}"] > 0 for x in "abcde"}
u = [(p, q_, int((D[p] & ~D[q_]).sum())) for p in "abcde" for q_ in "abcde" if p != q_]; print("DrivoR solved in one run and not in another:", u, min(x[2] for x in u), max(x[2] for x in u))
put("J DrivoR pairs of runs: tests solved in only one (fewest)", min(x[2] for x in u)); put("J DrivoR pairs of runs: tests solved in only one (most)", max(x[2] for x in u))

print("\n== K decimals in the figures")
e = pd.read_csv(OUT / "run_endings.csv"); print(e.to_string())
print("\n== N intervals of the test types")
gd = pd.read_csv(OUT / "group_diffs.csv"); EIGHT = [f"driver_{k}" for k in ("sol", "opus", "deepseek")] + list(FIVE)
gd = gd[gd.arm.isin(EIGHT) & (((gd.benchmark == "b2d") & (gd.split == "group") & (gd.group != "parking_exit")) | ((gd.benchmark == "hugsim") & (gd.split == "mode")))]
put("N number of intervals", len(gd)); put("N intervals that exclude 0", ((gd.ci_lo > 0) | (gd.ci_hi < 0)).sum()); put("N intervals entirely above 0", (gd.ci_lo > 0).sum())

print("\n== L B2D: the five systems together (a comparison chosen after seeing the data)")
w = W.loc["b2d"]; A_, R_ = w[list(FIVE)].to_numpy(), w[[f"drivor_{x}" for x in "abcde"]].to_numpy()
x = A_.mean(1) - R_.mean(1); rng = np.random.default_rng(SEED); Z = np.hstack([A_, R_]); obs, k, n = abs(x.mean()), 0, 1_000_000
for _ in range(n // 10_000):
    o = np.argsort(rng.random((10_000, *Z.shape)), axis=2)[:, :, :5]; s5 = np.take_along_axis(np.broadcast_to(Z, (10_000, *Z.shape)), o, axis=2).sum(2); k += int((np.abs((s5 / 5 - (Z.sum(1) - s5) / 5).mean(1)) >= obs - 1e-12).sum())
put("L B2D mean of the five systems minus mean of the five DrivoR runs", x.mean(), mean_ci(x), (k + 1) / (n + 1), 100)
x2 = five.loc["b2d"].mean(axis=1); put("L B2D mean of each system minus its DrivoR run of the same protocol", x2.mean(), mean_ci(x2), flip(x2), 100)
fam = TT.loc["b2d"].scenario_family.reindex(w.index); put("L as the first row but resampled by scenario family", x.mean(), mean_ci(x, fam), n=fam.nunique())
for a in FIVE:
    xx = (w[a] - w[[f"drivor_{q}" for q in "abcde"]].mean(axis=1)); put(f"L {a} minus mean of the five DrivoR runs", xx.mean(), mean_ci(xx), flip(xx))
for leave in FIVE:
    c = [a for a in FIVE if a != leave]; xx = w[c].mean(axis=1) - w[[f"drivor_{q}" for q in "abcde"]].mean(axis=1); put(f"L without {leave}", xx.mean(), mean_ci(xx))
three = w[["critic_sol", "critic_opus", "critic_deepseek"]].mean(axis=1) - w[["drivor_a", "drivor_b"]].mean(axis=1); put("L three scorers minus the two DrivoR runs of the same protocol", three.mean(), mean_ci(three), flip(three))

print("\n== M approximate reruns: SD of the paired differences")
pairs = {"Sol Direct Control medium/high": ("driver_sol", "driver_sol_high"), "Opus Direct Control medium/high": ("driver_opus", "driver_opus_high"), "Sol scorer low/medium": ("critic_sol_low", "critic_sol"), "Sol/Opus scorers": ("critic_sol", "critic_opus"), "Sol/DeepSeek scorers": ("critic_sol", "critic_deepseek"), "Opus/DeepSeek scorers": ("critic_opus", "critic_deepseek")}
for nm, (a, c) in pairs.items():
    for b in ("b2d", "hugsim"):
        if a not in W or c not in W:
            print("missing", a, c); continue
        x = (W[a] - W[c]).loc[b].dropna()
        if len(x) == 100:
            put(f"M {b} {nm}: SD", x.std(ddof=1)); put(f"M {b} {nm}: tests with the same score", (x.abs() < 1e-6).sum())
for b, rr in (("b2d", "abcde"), ("hugsim", "abd")):
    v = [(W[f"drivor_{p}"] - W[f"drivor_{q_}"]).loc[b].std(ddof=1) for i, p in enumerate(rr) for q_ in rr[i + 1:]]; put(f"M {b} DrivoR SD between two runs: smallest", min(v)); put(f"M {b} DrivoR SD between two runs: largest", max(v))
pd.DataFrame(rows).to_csv(DST / "audit_numbers.csv", index=False)
