#!/usr/bin/env python3
"""Numbers added after an independent review; writes out/review_numbers.csv (name, value). The comments explain each item. In the paper's own folder, check_numbers.py (not included here) uses this file to check the text."""
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; ROOT = H.parent; D = ROOT / "out"
rd = lambda p, **k: pd.read_csv(ROOT / p, dtype={"route": str}, low_memory=False, **k)
L = pd.read_csv(D / "tests_long.csv", dtype={"route": str}, low_memory=False); T = pd.read_csv(D / "tests.csv", dtype={"route": str})
W = L.pivot(index=["benchmark", "route"], columns="arm", values="score")
ARMS = ["driver_sol", "driver_opus", "driver_deepseek", "critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"]
out = []
add = lambda k, v: out.append((k, round(float(v), 4)))


def boot(d, groups=None, n=10000):
    """95% interval of the mean; with groups, whole groups are resampled."""
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    if groups is None:
        m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        g = pd.Series(d).groupby(np.asarray(groups)); s, c = g.sum().to_numpy(), g.size().to_numpy(); k = rng.integers(0, len(s), (n, len(s))); m = s[k].sum(1) / c[k].sum(1)
    return np.percentile(m, [2.5, 97.5])


# share of all driving plans that the scorer actually replaced (it reviews one plan in two); how often it rejects again after a rejection
d = rd("inputs/h2/decisions.csv"); d = d[d.arm == "deepseek_high"].sort_values(["benchmark", "route", "decision"])
for b, q in d.groupby("benchmark"):
    add(f"changed_{b}", 50 * q.replaced.mean())
    nxt = q.groupby("route").accepted.shift(-1); ok = nxt.notna(); add(f"reject_after_reject_{b}", 100 * (1 - nxt[(q.accepted == 0) & ok]).mean()); add(f"reject_after_accept_{b}", 100 * (1 - nxt[(q.accepted == 1) & ok]).mean())
# number of tests at least 30 points below the worst of the five DrivoR runs, or at least 30 points above the best
for b in ("b2d", "hugsim"):
    R = W.loc[b][[f"drivor_{x}" for x in "abcde"]]; lo, hi = R.min(axis=1), R.max(axis=1)
    for a in ARMS:
        add(f"far_below_{b}_{a}", (W.loc[b][a] <= lo - 30).sum()); add(f"far_above_{b}_{a}", (W.loc[b][a] >= hi + 30).sum())
    lw, hg = [], []
    for x in R:
        o = R.drop(columns=x); lw.append((R[x] <= o.min(axis=1) - 30).sum()); hg.append((R[x] >= o.max(axis=1) + 30).sum())
    add(f"far_below_{b}_drivor_round_max", max(lw)); add(f"far_above_{b}_drivor_round_max", max(hg))
# HUGSIM scenarios in which the Opus-orchestrated system waits until 100 s
h = L[L.benchmark == "hugsim"].copy(); h["q"] = 100 * h.score / h.progress.replace(0, np.nan)
PR, Q, SI, SC = [h.pivot(index="route", columns="arm", values=c) for c in ("progress", "q", "sim_s", "score")]
lim = (SI.engineer_opus >= 99.5) & (PR.engineer_opus < 97); add("wait_n_engineer_opus", lim.sum()); add("wait_n_drivor_e", ((SI.drivor_e >= 99.5) & (PR.drivor_e < 97)).sum())
for a in ("engineer_opus", "drivor_e"):
    add(f"wait_quality_{a}", Q.loc[lim, a].mean()); add(f"wait_progress_{a}", PR.loc[lim, a].mean()); add(f"wait_score_{a}", SC.loc[lim, a].mean())
# which tests are passed in each of the two modes
S = L.assign(ok=np.where(L.benchmark == "b2d", L.score >= 99.995, L.score >= 90)).pivot(index=["benchmark", "route"], columns="arm", values="ok")
for m in ("sol", "opus", "deepseek"):
    a, c = S[f"driver_{m}"].astype(bool), S[f"critic_{m}"].astype(bool)
    for k, v in (("both", a & c), ("only_driver", a & ~c), ("only_critic", ~a & c), ("neither", ~a & ~c)):
        add(f"solved_{k}_{m}", v.sum())
# Direct Control: frames in which the controller steers toward the route target point, on the 23 blocked routes and on the other 77 (summed over frames)
b = T[T.benchmark == "b2d"]; blk = set(b[b.scenario_family.isin(["Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays"])].route); assert len(blk) == 23
m1 = rd("inputs/h1/main_b2d.csv")
for m, q in m1.groupby("model"):
    k = q.route.isin(blk); add(f"target_blocked_{m}", 100 * q[k].target_point_frames.sum() / q[k].sim_steps.sum()); add(f"target_other_{m}", 100 * q[~k].target_point_frames.sum() / q[~k].sim_steps.sum())
# HUGSIM: DrivoR rerun on the same machine
h2 = rd("inputs/h2/hugsim_runs.csv"); w = h2.pivot(index="route", columns="arm", values="hd_score") * 100; x = (w["native_ours"] - w["native_ours_rerun"]).dropna()
add("rerun_n", len(x)); add("rerun_same", (x.abs() < 1e-6).sum()); add("rerun_sd", x.std()); add("rerun_max", x.abs().max())
# HD-Score computed along the path the car actually drove
wr = h2.pivot(index="route", columns="arm", values="hd_score_realized") * 100
for a, r, n in (("sol_medium", "native_collab", "sol"), ("opus_medium", "native_collab", "opus"), ("deepseek_high", "native_ours", "deepseek")):
    e = (wr[a] - wr[r]).dropna(); assert len(e) == 100; lo, hi = boot(e); add(f"realized_{n}", e.mean()); add(f"realized_lo_{n}", lo); add(f"realized_hi_{n}", hi)
# model time and driving time per HUGSIM scenario
h1 = rd("inputs/h1/main_hugsim.csv"); h3 = rd("inputs/h3/hugsim_runs.csv"); b3 = rd("inputs/h3/b2d_runs.csv"); b2 = rd("inputs/h2/b2d_runs.csv")
for m, q in h1.groupby("model"):
    add(f"scenario_model_s_driver_{m}", q.latency_total_s.mean())
L3 = L[L.benchmark == "hugsim"].groupby("arm").sim_s.mean()
for a in ARMS + ["drivor_a", "drivor_b"]:
    add(f"scenario_sim_s_{a}", L3[a])
main = {a: c for c, a in h3.groupby(["condition", "arm"]).size().index}
for (c, a), q in h3.groupby(["condition", "arm"]):
    add(f"scenario_model_s_engineer_{c}_{a}", q.dispatch_total_s.mean())
# real time of the whole exam (hours)
for m, q in m1.groupby("model"):
    add(f"exam_h_driver_{m}", (q.wall_s.sum() + h1[h1.model == m].wall_s.sum()) / 3600)
for (c, a), q in b3.groupby(["condition", "arm"]):
    r = h3[(h3.condition == c) & (h3.arm == a)]; add(f"exam_h_engineer_{c}_{a}", (q.worker_total_s.sum() + r.worker_total_s.sum()) / 3600)
for a, n in (("sol_medium", "sol"), ("opus_medium", "opus")):
    q = b2[b2.arm == a]; add(f"b2d_wall_per_s_critic_{n}", q.wall_s.sum() / q.sim_s.sum()); add(f"b2d_wall_h_critic_{n}", q.wall_s.sum() / 3600)
# tests of the same scene vary together: the standard error of the scorer-minus-DrivoR difference computed by scene, as a multiple of the one computed by test; the gain detectable with 80% power
sc = T[T.benchmark == "hugsim"].set_index("route").cluster; P = {"critic_sol": "drivor_a", "critic_opus": "drivor_a", "critic_deepseek": "drivor_b"}; se0, se1 = [], []
for a, r in P.items():
    e = W.loc["hugsim"][a] - W.loc["hugsim"][r]; n = len(e); c = (e - e.mean()).groupby(sc.reindex(e.index)).sum(); G = len(c); s0 = e.std() / np.sqrt(n); s1 = np.sqrt((c ** 2).sum() * G / (G - 1)) / n
    add(f"scene_se_ratio_{a}", s1 / s0); se0.append(s0); se1.append(s1)
add("scenes", G); z = 1.959964 + .841621; add("mde_hugsim_tests", z * np.sqrt(np.mean(np.square(se0)))); add("mde_hugsim_scenes", z * np.sqrt(np.mean(np.square(se1))))
pd.DataFrame(out, columns=["name", "value"]).to_csv(D / "review_numbers.csv", index=False)
print(len(out), "numbers"); print("\n".join(f"{k:45s}{v}" for k, v in out))
