#!/usr/bin/env python3
"""Sources of further numbers in the text: tests never solved, how obstacle routes ended, total numbers of runs and decisions, and DeepSeek before and after its version change. Run build_paper_data.py first."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE.parent / "out", HERE.parent
tests = pd.read_csv(OUT / "tests.csv")
tests["type"] = tests.group.where(tests.benchmark == "b2d", tests["mode"])
L = pd.read_csv(OUT / "tests_long.csv")
EIGHT = ["driver_sol", "driver_opus", "driver_deepseek", "critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"]

# 1) tests never solved in any run (including the variants and the five DrivoR runs)
P = L.pivot_table(index=["benchmark", "route"], columns="arm", values="solved")
N = pd.DataFrame(dict(any_run=P.max(axis=1) == 1, any_ranked=P[EIGHT].max(axis=1) == 1, all_ranked=P[EIGHT].min(axis=1) == 1)).reset_index()
N = N.merge(tests[["route", "benchmark", "type"]], on=["route", "benchmark"])
A = N.groupby(["benchmark", "type"]).agg(n=("route", "size"), solved_any_run=("any_run", "sum"), solved_any_ranked=("any_ranked", "sum"), solved_all_ranked=("all_ranked", "sum")).reset_index()
A["never"] = A.n - A.solved_any_run
A.to_csv(OUT / "never_solved.csv", index=False)
print(A.to_string(), "\n", A.groupby("benchmark")[["n", "solved_any_run", "solved_any_ranked", "solved_all_ranked", "never"]].sum())

# 2) how obstacle routes ended (the speed at each decision is recorded only for the DeepSeek critic)
t = tests[tests.benchmark == "b2d"][["route", "type"]].assign(route=lambda d: d.route.astype(str))
h2 = pd.read_csv(ROOT / "inputs/h2/b2d_runs.csv").assign(route=lambda d: d.route.astype(str))
d = pd.read_csv(ROOT / "inputs/h2/decisions.csv")
d = d[(d.benchmark == "b2d") & (d.arm == "deepseek_high")].assign(route=lambda x: x.route.astype(str))
rows = []
for r, g in d.groupby("route"):
    moving = g[g.speed_mps >= 0.5].sim_s
    rows.append(dict(route=r, end_s=g.sim_s.max(), standstill_at_end_s=g.sim_s.max() - (moving.max() if len(moving) else 0), share_still=(g.speed_mps < 0.1).mean()))
W = pd.DataFrame(rows).merge(t, on="route").merge(h2[h2.arm == "deepseek_high"][["route", "ended", "driving_score", "route_score"]], on="route")
W.to_csv(OUT / "standstill_critic_deepseek.csv", index=False)
o = W[(W.type == "obstacle") & (W.ended != "completed")]
h1 = pd.read_csv(ROOT / "inputs/h1/main_b2d.csv").assign(route=lambda x: x.route.astype(str)).merge(t, on="route")
q = h1[h1.type == "obstacle"]
R = [dict(what="obstacle routes", value=int((t.type == "obstacle").sum())), dict(what="critic_deepseek unfinished", value=len(o)),
     dict(what="critic_deepseek standstill at the end >= 60 s", value=int((o.standstill_at_end_s >= 60).sum())), dict(what="critic_deepseek median standstill at the end, s", value=o.standstill_at_end_s.median()),
     dict(what="critic_deepseek mean share of decisions below 0.1 m/s", value=o.share_still.mean())]
for m in ("Sol", "Opus", "DeepSeek"):
    R.append(dict(what=f"driver_{m.lower()} obstacle routes ended by the simulated-time limit", value=int((q[q.model == m].termination == "Failed - TickRuntime").sum())))
for a in ("native_collab", "native_ours", "sol_medium", "opus_medium", "deepseek_high"):
    R.append(dict(what=f"{a} obstacle routes ended by time or standstill", value=int(((h2[h2.arm == a].merge(t, on="route").query("type=='obstacle'")).ended == "time_or_stall").sum())))
pd.DataFrame(R).to_csv(OUT / "obstacle_waiting.csv", index=False)
print(pd.DataFrame(R).to_string())

# 3) totals
dec = pd.read_csv(ROOT / "inputs/h2/decision_stats.csv")
T = [dict(what="closed-loop runs without Gemini", value=int((L.arm != "critic_gemini").sum())), dict(what="DrivoR runs", value=int(L.arm.str.startswith("drivor").sum())),
     dict(what="driver decisions, three models, main setting", value=int(L[L.arm.isin(EIGHT[:3])].calls.sum())), dict(what="driver decisions, all settings", value=int(L[L.arm.str.startswith("driver")].calls.sum())),
     dict(what="plans reviewed by critic_deepseek", value=int(dec[dec.arm == "deepseek_high"].decisions.sum())), dict(what="dispatcher calls, four engineers", value=int(L[L.arm.str.startswith("engineer")].calls.sum()))]
pd.DataFrame(T).to_csv(OUT / "totals.csv", index=False)
print(pd.DataFrame(T).to_string())

# 4) DeepSeek changed the version behind its interface during the exam (change log: 2026-12-14, V4.1-Flash-1017 -> 1214).
#    The time of the change comes from the server fingerprint in the critic's replies: deepseek_fingerprints.csv (counted over the 34,889 raw replies saved from the API).
#    The driver's replies did not keep the fingerprint, so its runs can only be placed by their start and end times.
F = pd.read_csv(ROOT / "inputs/h2/deepseek_fingerprints.csv", parse_dates=["first_utc", "last_utc"])
old, new = F[F.fingerprint_first8 == "bc19ba97"], F[F.fingerprint_first8 == "73542ed2"]
t0, t1 = new.first_utc.min(), old.last_utc.max()
V = []
rng = np.random.default_rng(0)
for b, f in (("b2d", "main_b2d"), ("hugsim", "main_hugsim")):
    h = pd.read_csv(ROOT / f"inputs/h1/{f}.csv")
    h = h[h.model == "DeepSeek"].assign(route=lambda x: x.route.astype(str), s=lambda x: pd.to_datetime(x.started, utc=True), e=lambda x: pd.to_datetime(x.finished, utc=True))
    h["part"] = np.where(h.e < t0, "before", np.where(h.s > t1, "after", "across"))
    K = L[(L.benchmark == b)].assign(route=lambda x: x.route.astype(str)).pivot(index="route", columns="arm", values="score")
    for part, r in [("all", h.route)] + [(k, g.route) for k, g in h.groupby("part")]:
        x = (K.loc[r].critic_deepseek - K.loc[r].driver_deepseek).to_numpy()
        bs = x[rng.integers(0, len(x), (10_000, len(x)))].mean(axis=1)
        V.append(dict(benchmark=b, driver_runs=part, n=len(x), driver=K.loc[r].driver_deepseek.mean(), critic=K.loc[r].critic_deepseek.mean(), diff=x.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
pd.DataFrame(V).to_csv(OUT / "deepseek_versions.csv", index=False)
print(f"Version change window {t0} - {t1}\n", pd.DataFrame(V).round(2).to_string())

# ---------------------------------------------------------------- 5-13: numbers added in reply to review comments
W = {b: L[L.benchmark == b].assign(route=lambda d: d.route.astype(str)).pivot(index="route", columns="arm", values="score") for b in ("b2d", "hugsim")}
W["b2d"]["drivor_mean"] = W["b2d"][[f"drivor_{x}" for x in "abcde"]].mean(axis=1)
W["hugsim"]["drivor_mean"] = W["hugsim"][["drivor_a", "drivor_b", "drivor_d"]].mean(axis=1)
T = tests.assign(route=tests.route.astype(str))
kind = {b: T[T.benchmark == b].set_index("route").type for b in W}
OWN = dict(critic_sol="drivor_a", critic_opus="drivor_a", critic_deepseek="drivor_b", engineer_sol="drivor_e", engineer_opus="drivor_e", engineer_sol_high="drivor_d", engineer_opus_high="drivor_c")
DRV = ["driver_sol", "driver_opus", "driver_deepseek"]


def ci(x, B=10_000):
    x = np.asarray(x, float); r = np.random.default_rng(0)
    return np.percentile(x[r.integers(0, len(x), (B, len(x)))].mean(1), [2.5, 97.5])


def ci2(x, y, B=10_000):
    """Overall mark: the two benchmarks are resampled separately and weigh one half each."""
    x, y, r = np.asarray(x, float), np.asarray(y, float), np.random.default_rng(0)
    return np.percentile((x[r.integers(0, len(x), (B, len(x)))].mean(1) + y[r.integers(0, len(y), (B, len(y)))].mean(1)) / 2, [2.5, 97.5])


# 5) how much of the HUGSIM gain comes from the 22 scenarios with a slow car ahead (against the own DrivoR run)
slow = kind["hugsim"].isin(["medium_01", "medium_02"])
R = []
for a, r in OWN.items():
    d = W["hugsim"][a] - W["hugsim"][r]
    x, y = d[slow.loc[d.index]], d[~slow.loc[d.index]]
    R.append(dict(arm=a, ref=r, gain_100=d.mean(), n_slow=len(x), slow=x.mean(), slow_lo=ci(x)[0], slow_hi=ci(x)[1], share_slow=x.sum() / d.sum(), n_rest=len(y), rest=y.mean(), rest_lo=ci(y)[0], rest_hi=ci(y)[1]))
pd.DataFrame(R).to_csv(OUT / "slow_car_share.csv", index=False)
print(pd.DataFrame(R).round(2).to_string())

# 6) driver scores: without the routes where a real-time limit stopped DeepSeek / without the 10 pilot tests / without the 3 unscored routes
h1 = pd.read_csv(ROOT / "inputs/h1/main_b2d.csv").assign(route=lambda x: x.route.astype(str))
cut = set(h1[(h1.model == "DeepSeek") & h1.termination.isin(["Failed - decision timeout", "Failed - Agent crashed"])].route)
uns = set(h1[h1.termination.eq("unscored")].route)
pil = {b: set(pd.read_csv(ROOT / f"inputs/h1/pilot_ab_{b}.csv").route.astype(str)) for b in W}
assert len(cut) == 48 and len(uns) == 3 and all(len(v) == 5 and v <= set(W[b].index) for b, v in pil.items()), (len(cut), len(uns), pil)
R = []
for nm, drop in (("all tests", {"b2d": set(), "hugsim": set()}), ("without the 48 routes where a real-time limit stopped DeepSeek", {"b2d": cut, "hugsim": set()}),
                 ("without the 10 pilot tests", pil), ("without the 3 unscored routes", {"b2d": uns, "hugsim": set()})):
    K = {b: W[b].drop(index=list(drop[b])) for b in W}
    for a in DRV + ["drivor_mean"]:
        dx, dy = K["b2d"][a] - K["b2d"].drivor_mean, K["hugsim"][a] - K["hugsim"].drivor_mean
        R.append(dict(subset=nm, n_b2d=len(dx), n_hugsim=len(dy), arm=a, b2d=K["b2d"][a].mean(), hugsim=K["hugsim"][a].mean(), overall=(K["b2d"][a].mean() + K["hugsim"][a].mean()) / 2,
                      diff_overall=(dx.mean() + dy.mean()) / 2, lo=ci2(dx, dy)[0], hi=ci2(dx, dy)[1]))
pd.DataFrame(R).to_csv(OUT / "driver_subsets.csv", index=False)
print(pd.DataFrame(R).round(1).to_string())

# 7) cars standing still: the per-plan records of H2 (only the two arms we ran ourselves have them). For unfinished runs, within what distance the car stayed during the last 60 s
#    The paper's run read these records from the raw H2 run logs, which are not published. inputs/h2/b2d_plans.csv.gz holds the part of them used here:
#    time, speed and position of every plan in the counted attempt of each route, in the order of the raw logs (made by prep_b2d_plans.py).
PL = pd.read_csv(ROOT / "inputs/h2/b2d_plans.csv.gz", dtype={"route": str}, float_precision="round_trip")
acc, plans = {}, {}
for (fo_, ro_, at_), pg_ in PL.groupby(["folder", "route", "attempt"], sort=False):
    acc[(fo_, ro_)] = at_
    plans[(fo_, ro_, at_)] = [dict(sim_s=x0, speed_mps=x1, pose_xy=[x2, x3]) for x0, x1, x2, x3 in zip(pg_.sim_s, pg_.speed_mps, pg_.pose_x, pg_.pose_y)]
R = []
for folder, arm2, arm in (("native", "native_ours", "drivor_b"), ("deepseek", "deepseek_high", "critic_deepseek")):
    d = h2[h2.arm == arm2].set_index("route")
    for r in d.index:
        q_ = plans[(folder, r, acc[(folder, r)])]
        s_, v, xy = np.array([x["sim_s"] for x in q_]), np.array([x["speed_mps"] for x in q_]), np.array([x["pose_xy"] for x in q_])
        R.append(dict(arm=arm, route=r, type=kind["b2d"][r], ended=d.ended[r], end_s=s_[-1], moved_last_60s_m=np.linalg.norm(xy[s_ >= s_[-1] - 60] - xy[-1], axis=1).max(),
                      below_01_s=s_[-1] - (s_[v >= .1].max() if (v >= .1).any() else 0)))
Q = pd.DataFrame(R); Q.to_csv(OUT / "standing_by_route.csv", index=False)
Q["unfinished"] = Q.ended != "completed"
R = []
for (a, scope), g in [((a, "all"), g) for a, g in Q.groupby("arm")] + [((a, "obstacle"), g[g.type == "obstacle"]) for a, g in Q.groupby("arm")]:
    u = g[g.unfinished]; assert u.end_s.min() >= 60
    R.append(dict(arm=a, scope=scope, routes=len(g), unfinished=len(u), within_1m=int((u.moved_last_60s_m <= 1).sum()), within_2m=int((u.moved_last_60s_m <= 2).sum()), below_01_for_59s=int((u.below_01_s >= 59).sum())))
pd.DataFrame(R).to_csv(OUT / "standing.csv", index=False)
print(pd.DataFrame(R).to_string())

# 8) precision: SD of the paired differences between each condition and its reference, and the gain that 100 tests detect with 80% power
k = 1.959964 + .841621
R = []
for b in W:
    for a, r in [(a, "drivor_mean") for a in DRV] + list(OWN.items()):
        sd = (W[b][a] - W[b][r]).std()
        R.append(dict(benchmark=b, arm=a, ref=r, sd=sd, detectable_100=k * sd / 10, detectable_220=k * sd / np.sqrt(220), significant_220=1.959964 * sd / np.sqrt(220)))
R = pd.DataFrame(R)
for b in W:
    c = np.sqrt((R[(R.benchmark == b) & R.arm.str.startswith("critic")].sd ** 2).mean())
    R.loc[len(R)] = dict(benchmark=b, arm="critics, pooled", ref="", sd=c, detectable_100=k * c / 10, detectable_220=k * c / np.sqrt(220), significant_220=1.959964 * c / np.sqrt(220))
R.to_csv(OUT / "precision.csv", index=False)
print(R.round(1).to_string())

# 9) rank correlation of one DrivoR run with the mean of the other runs (measured like "system against the DrivoR mean")
R = []
for b, runs in (("b2d", "abcde"), ("hugsim", "abd")):
    for x in runs:
        rest = W[b][[f"drivor_{y}" for y in runs if y != x]].mean(axis=1)
        R.append(dict(benchmark=b, run=f"drivor_{x}", spearman_with_rest=W[b][f"drivor_{x}"].corr(rest, method="spearman")))
pd.DataFrame(R).to_csv(OUT / "drivor_single_vs_rest.csv", index=False)
print(pd.DataFrame(R).round(3).to_string())

# 10) solved tests with the same number of runs (five DrivoR runs against one run each of the five critics and engineers); other thresholds on HUGSIM
FIVE = ["critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"]
runs_all = [a for a in W["b2d"].columns if a not in ("drivor_mean", "critic_gemini")]
R = []
for b in W:
    for th in ([99.999] if b == "b2d" else [80, 85, 89.5, 90, 95]):
        ok = W[b] >= th
        R.append(dict(benchmark=b, threshold=th, drivor_five_runs=int(ok[[f"drivor_{x}" for x in "abcde"]].any(axis=1).sum()), critics_engineers_five_runs=int(ok[FIVE].any(axis=1).sum()),
                      ranked_systems=int(ok[[a for a in EIGHT]].any(axis=1).sum()), ranked_and_drivor=int(ok[EIGHT + [f"drivor_{x}" for x in "abcde"]].any(axis=1).sum()), any_run=int(ok[[a for a in runs_all if a in ok]].any(axis=1).sum()), drivor_mean_run=ok[[f"drivor_{x}" for x in ("abcde" if b == "b2d" else "abd")]].sum().mean(),
                      **{a: int(ok[a].sum()) for a in EIGHT}))
pd.DataFrame(R).to_csv(OUT / "solved_equal_runs.csv", index=False)
print(pd.DataFrame(R).to_string())

# 11) how long the driver runs last in the cut-in scenarios
x = L[(L.benchmark == "hugsim") & L.arm.isin(DRV) & L.route.isin(kind["hugsim"][kind["hugsim"] == "extreme_01"].index)]
R = x.groupby("arm").apply(lambda g: pd.Series(dict(n=len(g), four_decisions_or_fewer=int((g.calls <= 4).sum()), longer_than_30s=int((g.sim_s > 30).sum()), mean_progress_longer_than_30s=g[g.sim_s > 30].progress.mean(), max_progress_longer_than_30s=g[g.sim_s > 30].progress.max(), min_s=g[g.sim_s > 30].sim_s.min(), max_s=g.sim_s.max())), include_groups=False).reset_index()
R.to_csv(OUT / "cut_in_runs.csv", index=False)
print(R.round(1).to_string())

# 12) obstacle routes: which need the oncoming lane, which have slow cyclists
o_ = T[(T.benchmark == "b2d") & (T.type == "obstacle")]
R = o_.groupby("scenario_family").agg(routes=("route", "size")).reset_index()
R["oncoming_lane"] = R.scenario_family.str.contains("TwoWays")
R["slow_cyclists"] = R.scenario_family.str.startswith("HazardAtSideLane")
sol = P.loc["b2d"].drop(columns="critic_gemini").max(axis=1); sol.index = sol.index.astype(str)
R["never_solved"] = [int((sol.loc[o_[o_.scenario_family == f].route] == 0).sum()) for f in R.scenario_family]
R.to_csv(OUT / "obstacle_families.csv", index=False)
print(R.to_string(), R[["routes", "never_solved"]].sum().to_dict(), "oncoming lane", R[R.oncoming_lane].routes.sum())

# 13) number of and reasons for driver reruns (main setting, 600 runs over both benchmarks); dates of each batch of runs
a_ = pd.read_csv(ROOT / "inputs/h1/all_attempts.csv", low_memory=False)
m_ = a_[(a_.group == "main")].copy()
m_["net"] = m_.note.astype(str).str.contains("network", case=False) | m_.status_used.eq("network_outage")
key = ["model", "benchmark", "route"]
g_ = m_.groupby(key).agg(tries=("attempt", "size"), net=("net", "any"), slow=("status_used", lambda x: x.eq("simulator_slow").any()))
fin = m_[m_.counted == 1].set_index(key)
first = m_[m_.attempt == 1].set_index(key)
g_ = g_[(g_.tries > 1) & (fin.attempt.reindex(g_.index) > 1)]          # the scored attempt is not the first (an extra attempt after a decision timeout is not scored and not counted)
g_["reason"] = np.where(g_.net, "network", np.where(g_.slow, "simulator slow", "simulator or evaluator stopped"))
g_["has_score"] = [pd.notna(fin.loc[k_].score) or pd.notna(fin.loc[k_].partial_score) for k_ in g_.index]      # runs ended by the decision timeout only have partial_score
R = g_.reset_index().groupby(["reason", "model"]).agg(runs=("route", "size"), scored_by_repetition=("has_score", "sum")).reset_index()
R.to_csv(OUT / "driver_reruns.csv", index=False)
print(R.to_string(), "\ntotal", len(g_), g_.reason.value_counts().to_dict(), "network outages scored by a rerun", int(g_[g_.reason == "network"].has_score.sum()))
# what the drivers would score on B2D if the runs hit by a network outage or a slow simulator were all scored by their first attempt
h_ = h1.set_index(["model", "route"]).ds.fillna(0).copy()
for k_, q in first[first.status_used.isin(["network_outage", "simulator_slow"])].iterrows():
    h_[({"GPT-6.2 Sol": "Sol", "Claude Opus 5.5": "Opus", "DeepSeek V4.1 Flash": "DeepSeek"}[k_[0]], str(k_[2]))] = q.score if pd.notna(q.score) else q.partial_score
h_.groupby("model").mean().rename("b2d_first_attempts").to_csv(OUT / "driver_first_attempts.csv")
print(h_.groupby("model").mean().round(2).to_dict())
# driver runs ended by a time limit: 180 s per decision, 1 h per route (termination in h1)
lim = h1[h1.termination.isin(["Failed - decision timeout", "Failed - Agent crashed"])].groupby(["model", "termination"]).size().rename("routes").reset_index()
lim.to_csv(OUT / "driver_real_time_limits.csv", index=False); print(lim.to_string())
d_ = a_.assign(s=pd.to_datetime(a_.started, utc=True).dt.tz_convert("Asia/Singapore"), e=pd.to_datetime(a_.finished, utc=True).dt.tz_convert("Asia/Singapore")).groupby(["group", "model", "benchmark"]).agg(first=("s", "min"), last=("e", "max")).reset_index()
d_.to_csv(OUT / "driver_dates.csv", index=False)

# 14) the 23 obstacle routes where a static object blocks the lane: how many of all runs reached the end
X = L[(L.benchmark == "b2d") & (L.arm != "critic_gemini")].assign(route=lambda d: d.route.astype(str))
still = o_[~o_.scenario_family.str.startswith(("HazardAtSideLane", "InvadingTurn", "VehicleOpensDoor"))]
q_ = X[X.route.isin(still.route)]
R = pd.DataFrame([dict(routes=len(still), oncoming_lane=int(still.scenario_family.str.contains("TwoWays").sum()), runs=len(q_), runs_completed=int(q_.completed.sum()), solved=int(q_.solved.sum()),
                       completed_runs=" ".join(f"{r.arm}:{r.route}:{r.score:.1f}" for r in q_[q_.completed == 1].itertuples()))])
R.to_csv(OUT / "static_obstacles.csv", index=False)
print(R.to_string())

# 15) how far the car moved after standing still for 60 s (below 0.1 m/s): only runs with at least 30 s left afterwards, i.e. not ended early by any standstill rule
R = []
for (a_n, r_), at_ in acc.items():
    q = plans[(a_n, r_, at_)]
    t_s, v_s, p_s = (np.array([x_[k_] for x_ in q]) for k_ in ("sim_s", "speed_mps", "pose_xy"))
    s0 = None
    for k_ in range(len(t_s)):
        if v_s[k_] >= .1:
            s0 = None; continue
        s0 = t_s[k_] if s0 is None else s0
        if t_s[k_] - s0 >= 60:
            if t_s[-1] - t_s[k_] >= 30:
                R.append(dict(arm={"native": "drivor_b", "deepseek": "critic_deepseek"}[a_n], route=r_, stood_60s_at=t_s[k_], end_s=t_s[-1], moved_after_m=np.linalg.norm(p_s[k_:] - p_s[k_], axis=1).max()))
            break
R = pd.DataFrame(R).sort_values("moved_after_m", ascending=False)
R.to_csv(OUT / "after_standstill.csv", index=False)
print(R.round(2).to_string())
