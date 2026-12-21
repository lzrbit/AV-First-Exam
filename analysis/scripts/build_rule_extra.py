#!/usr/bin/env python3
"""Further numbers from the control experiment (car-following rule) used in the text; writes rule_numbers.csv (name, value). Run build_rule.py and prep_rule_steps.py first (the output of prep_rule_steps.py is included in inputs/control/).
Usage: build_rule_extra.py [runs_exam.csv] [folder to read and write rule_*.csv]. When only HUGSIM has been run, the Bench2Drive items are not written."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; ROOT = H.parent; OUT = ROOT / "out"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "inputs/control/runs_exam.csv"; D = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
rd = lambda p: pd.read_csv(p, dtype={"route": str}, low_memory=False)
X, L, T, C, ST = rd(SRC), rd(OUT / "tests_long.csv"), rd(OUT / "tests.csv"), rd(D / "rule_compare.csv"), rd(ROOT / "inputs/control/rule_steps_by_scenario.csv")
out = []; add = lambda k, v: out.append((k, round(float(v), 4)))


def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(0); return np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])


m = T[T.benchmark == "hugsim"].set_index("route")["mode"]; slow = m.index[m.isin(["medium_01", "medium_02"])]; rest = m.index[~m.isin(["medium_01", "medium_02"])]
b = L[(L.benchmark == "hugsim") & (L.arm == "drivor_b")].set_index("route").loc[m.index]; real = rd(ROOT / "inputs/h2/hugsim_runs.csv").pivot(index="route", columns="arm", values="hd_score_realized").native_ours.loc[m.index] * 100
# scores along the path the car actually drove: the rule and the three scorers, each minus its own DrivoR run; slow-car scenarios and the others separately
RZ = rd(ROOT / "inputs/h2/hugsim_runs.csv").pivot(index="route", columns="arm", values="hd_score_realized").loc[m.index] * 100; cl = T[T.benchmark == "hugsim"].set_index("route").cluster.loc[m.index]


def flip(d):
    """As in build_rule.py: scenarios on the same street are flipped together."""
    s = d.groupby(cl[d.index].to_numpy()).sum().to_numpy(); s = s[abs(s) > 1e-9]; rng, k = np.random.default_rng(0), 0
    for _ in range(50): k += int((abs((rng.integers(0, 2, (20000, len(s)), dtype=np.int8) * 2 - 1) @ s) >= abs(s.sum()) - 1e-9).sum())
    return (k + 1) / 1_000_001


RS = X[X.benchmark == "hugsim"].pivot(index="route", columns="version", values="score_realized").loc[m.index]
for n, d in (("image", RS.image - RZ.native_ours), ("true", RS.true - RZ.native_ours), ("critic_sol", RZ.sol_medium - RZ.native_collab), ("critic_opus", RZ.opus_medium - RZ.native_collab), ("critic_deepseek", RZ.deepseek_high - RZ.native_ours)):
    for sub, idx in (("slow", slow), ("other", rest)):
        lo, hi = boot(d[idx]); add(f"realized_{sub}_{n}", d[idx].mean()); add(f"realized_{sub}_lo_{n}", lo); add(f"realized_{sub}_hi_{n}", hi)
    add(f"realized_p_{n}", flip(d))
# in Direct Control, how many points the three models gain over DrivoR (mean of its three distinct runs) in the slow-car scenarios
HW = L[L.benchmark == "hugsim"].pivot(index="route", columns="arm", values="score").loc[m.index]; dm = HW[["drivor_a", "drivor_b", "drivor_d"]].mean(axis=1)
for a_ in ("driver_sol", "driver_opus", "driver_deepseek"): d = (HW[a_] - dm)[slow]; lo, hi = boot(d); add(f"slow_{a_}", d.mean()); add(f"slow_lo_{a_}", lo); add(f"slow_hi_{a_}", hi)
# do the rule and the agents gain on the same tests: of the tests where the five systems on average beat DrivoR (mean of its runs) by more than 10 points, on how many does the rule also gain more than 10; one DrivoR run against the others gives the noise floor
FIVE_ = ["critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"]


def same(bm, rounds, rows):
    w = L[L.benchmark == bm].pivot(index="route", columns="arm", values="score").loc[rows]; ref = w[rounds].mean(axis=1); up = (w[FIVE_].mean(axis=1) - ref) > 10; y = X[X.benchmark == bm].pivot(index="route", columns="version", values="score").loc[rows]
    add(f"same_n_{bm}", up.sum()); one = [int(((w[q] - w[[x for x in rounds if x != q]].mean(axis=1))[up] > 10).sum()) for q in rounds]; add(f"same_drivor_lo_{bm}", min(one)); add(f"same_drivor_hi_{bm}", max(one))
    for v in ("image", "true"): add(f"same_{v}_{bm}", ((y[v] - ref)[up] > 10).sum()); add(f"same_rule_n_{v}_{bm}", ((y[v] - ref) > 10).sum())
    add(f"zero_{bm}", (((w[FIVE_].mean(axis=1) - ref).abs() < 1) & ((y["image"] - ref).abs() < 1)).sum())          # the points stacked at the origin in Figure 6(d)(e)
    part = []          # a fair comparison: pick the tests by the mean of the other four systems and check whether the remaining one also gains
    for a_ in FIVE_:
        u_ = (w[[x for x in FIVE_ if x != a_]].mean(axis=1) - ref) > 10; part.append(100 * ((w[a_] - ref)[u_] > 10).mean())
    add(f"same_fifth_lo_{bm}", min(part)); add(f"same_fifth_hi_{bm}", max(part))


same("hugsim", ["drivor_a", "drivor_b", "drivor_d"], m.index)
eo = L[(L.benchmark == "hugsim") & (L.arm == "engineer_opus")].set_index("route").loc[m.index]; w_ = m.index[(eo.sim_s >= 99.5) & (eo.progress < 97)]; add("wait_engineer_opus", len(w_)); add("wait_slow_engineer_opus", len(set(w_) & set(slow)))          # of the scenarios still on the way at 100 s, how many are slow-car scenarios
never = L[L.benchmark == "hugsim"].assign(ok=lambda x: x.score >= 90).groupby("route").ok.any(); never = never.index[~never]; assert len(never) == 45
add("realized_drivor_b", real.mean())
for v in ("image", "true"):
    x = X[(X.benchmark == "hugsim") & (X.version == v)].set_index("route").loc[m.index]; p1, q1, p0, q0 = x.progress / 100, x.quality, b.progress / 100, b.quality
    assert (p1 * q1 - x.score).abs().max() < 1e-6 and (p0 * q0 - b.score).abs().max() < 1e-6
    for k, d in (("further", (p1 - p0) * (q0 + q1) / 2), ("better", (q1 - q0) * (p0 + p1) / 2), ("realized", x.score_realized - real)):
        lo, hi = boot(d); add(f"{k}_{v}", d.mean()); add(f"{k}_lo_{v}", lo); add(f"{k}_hi_{v}", hi)
    add(f"score_{v}", x.score.mean()); add(f"solved_hugsim_{v}", (x.score >= 90).sum()); add(f"solved_slow_{v}", (x.score[slow] >= 90).sum()); add(f"solved_never_{v}", (x.score[never] >= 90).sum())
    s = ST[ST.version == v].set_index("route").loc[m.index]; assert (s.n == x.steps).all() and (s.limited == x.steps_limited).all()
    add(f"limited_share_{v}", 100 * (s.limited / s.n).mean()); add(f"limited_median_{v}", 100 * (s.limited / s.n).median()); add(f"never_limited_{v}", (s.limited == 0).sum())
    k = s.index[s.limited == 0]; dd = (x.score - b.score)[k]; add(f"never_limited_same_{v}", (dd.abs() < 1e-6).sum()); add(f"never_limited_mean_{v}", dd.mean()); add(f"never_limited_worst_{v}", dd.min()); add(f"never_limited_best_{v}", dd.max())
    add(f"beyond_share_{v}", 100 * s.beyond.sum() / s.limited.sum()); to = m.index[(x.sim_s >= 99.5) & (x.progress < 97)]; add(f"timeout_{v}", len(to))          # steps where the car ahead is further away than the whole plan; the car still on the way at 100 s
    for k, z in (("progress", x.progress[to].mean()), ("progress_drivor", b.progress[to].mean()), ("score", x.score[to].mean()), ("score_drivor", b.score[to].mean())): add(f"timeout_{k}_{v}", z)
    for typ in ("extreme_01", "hard_01"):
        q = s[m == typ]; hit = q[(q.limited > 0) & (q.limited_added == 0) & (q.gap_med > 25) & (q.end_gap < 1)]; add(f"{typ}_limited_{v}", (q.limited > 0).sum()); add(f"{typ}_far_then_hit_{v}", len(hit))
        if len(hit):
            add(f"{typ}_far_steps_{v}", hit.far.sum()); add(f"{typ}_far_beyond_{v}", hit.far_beyond.sum()); add(f"{typ}_far_loss_{v}", (x.score - b.score)[hit.index].sum()); add(f"{typ}_loss_{v}", (x.score - b.score)[q.index].sum()); add(f"{typ}_far_lo_{v}", hit.gap_med.min()); add(f"{typ}_far_hi_{v}", hit.gap_med.max()); add(f"{typ}_far_drivor_{v}", b.score[hit.index].mean()); add(f"{typ}_far_rule_{v}", x.score[hit.index].mean())
for a in ("drivor_b", "critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus", "driver_sol"):
    z = L[(L.benchmark == "hugsim") & (L.arm == a)].set_index("route").score; add(f"solved_slow_{a}", (z[slow] >= 90).sum())
tune = pd.read_csv(ROOT / "inputs/control/tuning_scores.csv"); add("tune_n", len(tune)); add("tune_scenes", tune.scene.nunique()); assert not set(tune.scenario) & set(m.index)
for k, c in (("drivor", "drivor"), ("image", "image_treiber_margin0"), ("true", "true_treiber_margin0")):
    assert tune[c].notna().all(); add(f"tune_{k}", tune[c].mean())
for k, c in (("image", "image_treiber_margin0"), ("true", "true_treiber_margin0")):
    d = tune[c] - tune.drivor; lo, hi = boot(d); add(f"tune_gain_{k}", d.mean()); add(f"tune_gain_lo_{k}", lo); add(f"tune_gain_hi_{k}", hi)
sel = tune.type.isin(["medium_00", "medium_01", "medium_02"]); cu = tune.type == "extreme_01"; add("tune_cut_n", cu.sum())          # how much of the gain comes from the 41 scenarios used to choose the parameters; the other 71; the 10 cut-ins
for k, c in (("image", "image_treiber_margin0"), ("true", "true_treiber_margin0")):
    d = tune[c] - tune.drivor; add(f"tune_share_{k}", 100 * d[sel].sum() / d.sum())
    for n, w in (("rest", ~sel), ("cut", cu)):
        lo, hi = boot(d[w]); add(f"tune_{n}_{k}", d[w].mean()); add(f"tune_{n}_lo_{k}", lo); add(f"tune_{n}_hi_{k}", hi)
add("tune_slow_n", tune.type.isin(["medium_01", "medium_02"]).sum())

Y = X[X.benchmark == "b2d"]
if len(Y) == 200:
    r = T[T.benchmark == "b2d"].set_index("route"); blk = r.index[r.scenario_family.isin(["Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays", "ParkedObstacle", "ParkedObstacleTwoWays"])]; assert len(blk) == 23
    nv = L[L.benchmark == "b2d"].assign(ok=lambda x: x.score >= 100 - 1e-6).groupby("route").ok.any(); nv = nv.index[~nv]; assert len(nv) == 44
    bb = L[(L.benchmark == "b2d") & (L.arm == "drivor_b")].set_index("route").loc[r.index]
    for v in ("image", "true"):
        x = Y[Y.version == v].set_index("route").loc[r.index]
        add(f"score_b2d_{v}", x.score.mean()); add(f"solved_b2d_{v}", (x.score >= 100 - 1e-6).sum()); add(f"solved_never_b2d_{v}", (x.score[nv] >= 100 - 1e-6).sum()); add(f"progress_b2d_{v}", x.progress.mean()); add(f"completed_b2d_{v}", (x.progress >= 99.995).sum())
        add(f"blocked_completed_{v}", (x.progress[blk] >= 99.995).sum()); add(f"limited_share_b2d_{v}", 100 * (x.steps_limited / x.steps).mean()); add(f"never_limited_b2d_{v}", (x.steps_limited == 0).sum())
        p1, q1, p0, q0 = x.progress / 100, x.quality, bb.progress / 100, bb.quality
        for k, d in (("further", (p1 - p0) * (q0 + q1) / 2), ("better", (q1 - q0) * (p0 + p1) / 2)):
            if d.notna().all():
                lo, hi = boot(d); add(f"{k}_b2d_{v}", d.mean()); add(f"{k}_b2d_lo_{v}", lo); add(f"{k}_b2d_hi_{v}", hi)
    same("b2d", [f"drivor_{k}" for k in "abcde"], r.index)
    # routes with a collision with another vehicle; mean of the five agent systems minus the rule (a post-hoc comparison); mean of the two versions minus the mean of the five DrivoR runs
    w = L[L.benchmark == "b2d"].pivot(index="route", columns="arm", values="score").loc[r.index]; five = w[["critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"]].mean(axis=1); five0 = w[[f"drivor_{k}" for k in "abcde"]].mean(axis=1)
    y = Y.pivot(index="route", columns="version", values="score").loc[r.index]; inf = Y.assign(infractions=Y.infractions.fillna("")).pivot(index="route", columns="version", values="infractions").loc[r.index]
    for v in ("image", "true"):
        for k, t in (("vehicle", "collisions_vehicle"), ("pedestrian", "collisions_pedestrian"), ("layout", "collisions_layout"), ("red_light", "red_light"), ("blocked", "vehicle_blocked")):
            add(f"{k}_b2d_{v}", inf[v].str.contains(t).sum())
        st_ = Y[Y.version == v].set_index("route").status.loc[r.index]; add(f"end_blocked_b2d_{v}", st_.str.contains("blocked").sum()); add(f"end_tick_b2d_{v}", st_.str.contains("TickRuntime").sum()); add(f"sim_s_b2d_{v}", Y[Y.version == v].sim_s.mean())
    ev_ = pd.read_csv(OUT / "b2d_events.csv").set_index("arm"); add("progress_b2d_drivor_b", bb.progress.mean()); add("vehicle_b2d_drivor_b", ev_.loc["drivor_b"].vehicle); add("completed_b2d_drivor_b", (bb.progress >= 99.995).sum())
    allr = w[[f"drivor_{k}" for k in "abcde"]]          # routes more than 5 points above (below) all five DrivoR runs: not a matter of one lucky or unlucky run
    for v in ("image", "true"):
        up, dn = y[v] > allr.max(axis=1) + 5, y[v] < allr.min(axis=1) - 5; add(f"above_five_b2d_{v}", up.sum()); add(f"below_five_b2d_{v}", dn.sum()); add(f"above_five_points_b2d_{v}", (y[v] - five0)[up].sum() / len(y)); add(f"below_five_points_b2d_{v}", (y[v] - five0)[dn].sum() / len(y))
    for a_ in ("critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"): add(f"above_five_b2d_{a_}", (w[a_] > allr.max(axis=1) + 5).sum()); add(f"below_five_b2d_{a_}", (w[a_] < allr.min(axis=1) - 5).sum())
    for n, d in (("five_minus_image", five - y["image"]), ("five_minus_true", five - y["true"]), ("five_minus_both", five - y.mean(axis=1)), ("both_minus_drivor", y.mean(axis=1) - five0), ("five_minus_drivor", five - five0)):
        lo, hi = boot(d); add(f"{n}_b2d", d.mean()); add(f"{n}_b2d_lo", lo); add(f"{n}_b2d_hi", hi)
    # without the three parking-exit routes: DrivoR's own runs differ most on these three, and most of the rule's gain on Bench2Drive comes from them. Each minus its own run
    pk = L[(L.benchmark == "b2d") & (L.group == "parking_exit")].route.unique(); assert len(pk) == 3; keep = r.index[~r.index.isin(pk)]; OWN = {"critic_sol": "a", "critic_opus": "a", "critic_deepseek": "b", "engineer_sol": "e", "engineer_opus": "e"}
    five_own = sum(w[a_] - w[f"drivor_{k}"] for a_, k in OWN.items()) / 5
    for n, d in (("image", y["image"] - w.drivor_b), ("true", y["true"] - w.drivor_b), ("five", five_own), ("five_minus_image", five - y["image"])):
        lo, hi = boot(d[keep]); add(f"noparking_{n}", d[keep].mean()); add(f"noparking_lo_{n}", lo); add(f"noparking_hi_{n}", hi); add(f"parking_points_{n}", d[pk].sum() / len(d))
    add("parking_drivor_lo", w.loc[pk, [f"drivor_{k}" for k in "abcde"]].min().min()); add("parking_drivor_hi", w.loc[pk, [f"drivor_{k}" for k in "abcde"]].max().max())
    # overall mark with the HUGSIM half replaced by the score "along the path the car actually drove", each minus its own run (the orchestrated systems have no such score); the two simulators resampled separately
    RH = {"image": RS.image - RZ.native_ours, "true": RS.true - RZ.native_ours, "critic_sol": RZ.sol_medium - RZ.native_collab, "critic_opus": RZ.opus_medium - RZ.native_collab, "critic_deepseek": RZ.deepseek_high - RZ.native_ours}
    RB_ = {"image": y["image"] - w.drivor_b, "true": y["true"] - w.drivor_b, **{a_: w[a_] - w[f"drivor_{OWN[a_]}"] for a_ in ("critic_sol", "critic_opus", "critic_deepseek")}}
    for n in RH:
        d1, d2 = RB_[n].to_numpy(), RH[n].to_numpy(); rng = np.random.default_rng(0); z = (d1[rng.integers(0, len(d1), (10000, len(d1)))].mean(1) + d2[rng.integers(0, len(d2), (10000, len(d2)))].mean(1)) / 2
        add(f"mark_realized_{n}", (d1.mean() + d2.mean()) / 2); add(f"mark_realized_lo_{n}", np.percentile(z, 2.5)); add(f"mark_realized_hi_{n}", np.percentile(z, 97.5))
    # HUGSIM scenarios at least 30 points below the worst DrivoR run or at least 30 points above the best (counted as for the scorers in Section 3.5 of the paper)
    rh = HW[["drivor_a", "drivor_b", "drivor_d"]]; yh = X[X.benchmark == "hugsim"].pivot(index="route", columns="version", values="score").loc[m.index]
    for v in ("image", "true"):
        bad = m.index[(rh.min(axis=1) - yh[v]) >= 30]; add(f"spoil_{v}", len(bad)); add(f"shine_{v}", ((yh[v] - rh.max(axis=1)) >= 30).sum()); els = [k for k in bad if m[k] != "extreme_01"]; ls = (yh[v] - HW.drivor_b)[els]
        add(f"spoil_else_{v}", len(els)); add(f"spoil_else_lo_{v}", -ls.max()); add(f"spoil_else_hi_{v}", -ls.min())
        for k in ("hard_01", "medium_02", "medium_00"): add(f"spoil_{k}_{v}", sum(m[q] == k for q in els))
pd.DataFrame(out, columns=["name", "value"]).to_csv(D / "rule_numbers.csv", index=False); print(pd.DataFrame(out, columns=["name", "value"]).to_string())
