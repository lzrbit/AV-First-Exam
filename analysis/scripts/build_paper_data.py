#!/usr/bin/env python3
"""Combines the results of H1, H2 and H3 into one data set. The numbers in the text, tables and figures of the paper come from here.

Usage (from any directory):
    python3 analysis/scripts/build_paper_data.py

Reads only: inputs/h1/, inputs/h2/, inputs/h3/.
Writes: out/*.csv.

The same statistics throughout: tests (routes) are paired; 10,000 bootstrap resamples, seed 0, 95% percentile intervals.
The internal H2 and H3 summaries used 5,000 resamples, so their interval ends differ slightly from these; means and differences are identical.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
H1, H2, H3 = ROOT / "inputs/h1", ROOT / "inputs/h2", ROOT / "inputs/h3"
B, SEED = 10_000, 0

MODEL = {"Sol": "GPT-6.2 Sol", "Opus": "Claude Opus 5.5", "DeepSeek": "DeepSeek V4.1 Flash",
         "Gemini": "Gemini 4 Carbon", "DrivoR": "DrivoR"}

# ---------------------------------------------------------------- list of conditions
ARMS = [
    # arm, exam, role, model, effort, protocol, paired DrivoR run (own native), main result or not
    ("drivor_a", "baseline", "specialist", "DrivoR", "", "4 Hz", "", 1),
    ("drivor_b", "baseline", "specialist", "DrivoR", "", "4 Hz", "", 1),
    ("drivor_c", "baseline", "specialist", "DrivoR", "", "4 Hz", "", 1),
    ("drivor_d", "baseline", "specialist", "DrivoR", "", "4 Hz", "", 1),
    ("drivor_e", "baseline", "specialist", "DrivoR", "", "20 Hz", "", 1),
    ("driver_sol", "driver", "driver", "Sol", "medium", "", "", 1),
    ("driver_opus", "driver", "driver", "Opus", "medium", "", "", 1),
    ("driver_deepseek", "driver", "driver", "DeepSeek", "high", "", "", 1),
    ("driver_sol_high", "driver", "driver", "Sol", "high", "", "", 0),
    ("driver_opus_high", "driver", "driver", "Opus", "high", "", "", 0),
    ("critic_sol", "critic", "critic", "Sol", "medium", "", "drivor_a", 1),
    ("critic_opus", "critic", "critic", "Opus", "medium", "", "drivor_a", 1),
    ("critic_deepseek", "critic", "critic", "DeepSeek", "high", "", "drivor_b", 1),
    ("critic_sol_low", "critic", "critic", "Sol", "low", "", "drivor_a", 0),
    ("critic_gemini", "critic", "critic", "Gemini", "medium", "", "drivor_b", 0),
    ("engineer_sol", "engineer", "engineer", "Sol", "medium", "full-trajectory", "drivor_e", 1),
    ("engineer_opus", "engineer", "engineer", "Opus", "medium", "full-trajectory", "drivor_e", 1),
    ("engineer_sol_high", "engineer", "engineer", "Sol", "high", "speed-only", "drivor_d", 1),
    ("engineer_opus_high", "engineer", "engineer", "Opus", "high", "speed-only", "drivor_c", 1),
]
arms = pd.DataFrame(ARMS, columns=["arm", "exam", "role", "model", "effort", "protocol", "own_native", "main"])
arms["model_name"] = arms.model.map(MODEL)
arms.to_csv(OUT / "arms.csv", index=False)

# ---------------------------------------------------------------- long table, one row per test
rows = []


def add(arm, bench, route, score, progress=None, quality=None, **kw):
    rows.append(dict(arm=arm, benchmark=bench, route=str(route), score=score, progress=progress, quality=quality, **kw))


h1b = pd.concat([pd.read_csv(H1 / "main_b2d.csv"), pd.read_csv(H1 / "high_b2d.csv")])
h1h = pd.concat([pd.read_csv(H1 / "main_hugsim.csv"), pd.read_csv(H1 / "high_hugsim.csv")])
name1 = {("main", "Sol"): "driver_sol", ("main", "Opus"): "driver_opus", ("main", "DeepSeek"): "driver_deepseek",
         ("high", "Sol"): "driver_sol_high", ("high", "Opus"): "driver_opus_high"}
for d, bench in ((h1b, "b2d"), (h1h, "hugsim")):
    for r in d.itertuples():
        g = "main" if r.group == "main" else "high"
        if bench == "b2d" and r.route_set != "shared100":
            continue
        arm = name1[(g, r.model)]
        if bench == "b2d":
            s = 0.0 if pd.isna(r.ds) else r.ds
            add(arm, bench, r.route, s, 0.0 if pd.isna(r.rc) else r.rc, None if pd.isna(r.penalty) else 100 * r.penalty,
                completed=0 if pd.isna(r.route_completed) else int(r.route_completed),
                sim_s=r.sim_time_s, model_s=r.latency_total_s, calls=r.decisions,
                tokens_in=r.input_tokens, tokens_out=r.output_tokens)
        else:
            s = 0.0 if pd.isna(r.hdscore) else 100 * r.hdscore
            add(arm, bench, r.route, s, 0.0 if pd.isna(r.rc) else 100 * r.rc, None if pd.isna(r.pdms) else 100 * r.pdms,
                sim_s=r.sim_time_s, model_s=r.latency_total_s, calls=r.decisions,
                tokens_in=r.input_tokens, tokens_out=r.output_tokens)

name2 = {"native_collab": "drivor_a", "native_ours": "drivor_b", "sol_medium": "critic_sol", "sol_low": "critic_sol_low",
         "opus_medium": "critic_opus", "deepseek_high": "critic_deepseek", "gemini_medium": "critic_gemini"}
h2b, h2h = pd.read_csv(H2 / "b2d_runs.csv"), pd.read_csv(H2 / "hugsim_runs.csv")
for r in h2b.itertuples():
    if r.arm in name2:
        add(name2[r.arm], "b2d", r.route, r.driving_score, r.route_score, 100 * r.penalty, completed=int(r.ended == "completed"),
            sim_s=r.sim_s, model_s=r.model_time_s, calls=r.model_calls, tokens_in=r.tokens_in, tokens_out=r.tokens_out)
for r in h2h.itertuples():
    if r.arm in name2:
        add(name2[r.arm], "hugsim", r.route, 100 * r.hd_score, 100 * r.rc, 100 * r.pdms,
            sim_s=.25 * r.eval_steps, model_s=r.model_time_s, calls=r.model_calls, tokens_in=r.tokens_in, tokens_out=r.tokens_out)

h3b, h3h = pd.read_csv(H3 / "b2d_runs.csv"), pd.read_csv(H3 / "hugsim_runs.csv")
nat3 = {"opus_high": "drivor_c", "gpt_high": "drivor_d", "opus_medium": "drivor_e"}
har3 = {"opus_high": "engineer_opus_high", "gpt_high": "engineer_sol_high", "opus_medium": "engineer_opus", "gpt_medium": "engineer_sol"}
for d, bench in ((h3b, "b2d"), (h3h, "hugsim")):
    for r in d.itertuples():
        arm = nat3.get(r.condition) if r.arm == "native" else har3[r.condition]
        if arm is None:        # the native run of gpt_medium is the same run as that of opus_medium
            continue
        step = .25 if (bench == "hugsim" or r.effort == "high") else .05
        kw = dict(sim_s=step * r.steps, model_s=r.dispatch_total_s, calls=r.dispatch_calls, tokens_in=r.tokens_in, tokens_out=r.tokens_out)
        if bench == "b2d":
            add(arm, bench, r.route, r.driving_score, r.route_completion_pct, None, completed=int(r.route_completed), **kw)
        else:
            add(arm, bench, r.route, 100 * r.hd_score, 100 * r.rc, None, **kw)

L = pd.DataFrame(rows)
# test information
info_b = pd.read_csv(H2 / "b2d_by_route.csv")[["route", "town", "scenario_family", "renderer_quality"]].astype({"route": str})
grp = pd.read_csv(H1 / "b2d_scores.csv")[["route", "scenario_group"]].astype({"route": str})
info_b = info_b.merge(grp, on="route").assign(benchmark="b2d", cluster=lambda d: d.route).rename(columns={"scenario_group": "group"})
info_h = pd.read_csv(H2 / "hugsim_by_route.csv")[["route", "dataset", "scene", "level", "added_vehicles", "adversarial_vehicles"]]
mode = pd.read_csv(H1 / "hugsim_scores.csv")[["route", "mode", "rear_cameras"]]
info_h = info_h.merge(mode, on="route").assign(benchmark="hugsim").rename(columns={"level": "group", "scene": "cluster"})
tests = pd.concat([info_b, info_h], ignore_index=True)
tests.to_csv(OUT / "tests.csv", index=False)
L = L.merge(tests[["benchmark", "route", "group", "cluster"]], on=["benchmark", "route"], how="left", validate="many_to_one")
assert L.group.notna().all()
L["solved"] = np.where(L.benchmark.eq("b2d"), L.score >= 99.999, L.score >= 90.0).astype(int)
n = L.groupby(["arm", "benchmark"]).route.nunique().unstack()
assert (n.drop(["critic_gemini", "critic_sol_low"]) == 100).all().all(), n
assert not L.duplicated(["arm", "benchmark", "route"]).any()
L.to_csv(OUT / "tests_long.csv", index=False)

W = {b: L[L.benchmark == b].pivot(index="route", columns="arm", values="score") for b in ("b2d", "hugsim")}
S = {b: L[L.benchmark == b].pivot(index="route", columns="arm", values="solved") for b in ("b2d", "hugsim")}
PR = {b: L[L.benchmark == b].pivot(index="route", columns="arm", values="progress") for b in ("b2d", "hugsim")}
cl = info_h.set_index("route").cluster
# DrivoR baseline: on B2D the five runs all differ; on HUGSIM runs a, c and e are almost identical, so only a, b and d are counted
NAT = {"b2d": ["drivor_a", "drivor_b", "drivor_c", "drivor_d", "drivor_e"], "hugsim": ["drivor_a", "drivor_b", "drivor_d"]}
for b in W:
    W[b]["drivor_mean"] = W[b][NAT[b]].mean(axis=1)
    S[b]["drivor_mean"] = S[b][NAT[b]].mean(axis=1)
    PR[b]["drivor_mean"] = PR[b][[a for a in NAT[b] if PR[b][a].notna().all()]].mean(axis=1)


# ---------------------------------------------------------------- statistics
def boot(x, groups=None):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    if groups is None:
        m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    else:
        g = pd.Series(x).groupby(np.asarray(groups))
        s, k = g.sum().to_numpy(), g.size().to_numpy()
        i = rng.integers(0, len(s), (B, len(s)))
        m = s[i].sum(1) / k[i].sum(1)
    return np.percentile(m, [2.5, 97.5])


def flip(d, draws=400_000, groups=None):
    """Paired sign-flip test of the mean difference (two-sided). Zero differences stay in the mean and stay zero when flipped. When groups gives the scenes, the tests of one scene are flipped together (they are correlated)."""
    d = np.asarray(d, float)
    n, obs = len(d), abs(d.mean())
    x = d if groups is None else pd.Series(d).groupby(np.asarray(groups)).sum().to_numpy()
    nz = x[np.abs(x) > 1e-9]
    rng = np.random.default_rng(SEED)
    k = done = 0
    while done < draws:
        m = min(20_000, draws - done)
        k += int((np.abs((rng.integers(0, 2, (m, len(nz)), dtype=np.int8) * 2 - 1) @ nz) / n >= obs - 1e-12).sum())
        done += m
    return (k + 1) / (draws + 1)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty(len(p))
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i]))
        out[i] = run
    return out


def overall(arm):
    """Overall mark: the mean of the 200 tests (each 0-100); stratified resampling, 100 tests from each benchmark."""
    a, b = W["b2d"][arm].to_numpy(), W["hugsim"][arm].to_numpy()
    rng = np.random.default_rng(SEED)
    m = (a[rng.integers(0, 100, (B, 100))].mean(1) + b[rng.integers(0, 100, (B, 100))].mean(1)) / 2
    return (a.mean() + b.mean()) / 2, *np.percentile(m, [2.5, 97.5])


# 1) scores of each condition
out = []
for arm in list(arms.arm) + ["drivor_mean"]:
    for b in ("b2d", "hugsim"):
        if arm not in W[b] or W[b][arm].dropna().empty:
            continue
        x = W[b][arm].dropna()
        lo, hi = boot(x)
        d = L[(L.arm == arm) & (L.benchmark == b)]
        out.append(dict(arm=arm, benchmark=b, n=len(x), mean=x.mean(), ci_lo=lo, ci_hi=hi, sd=x.std(), median=x.median(),
                        solved=S[b][arm].sum(), progress=PR[b][arm].mean(),
                        quality=np.nan if d.empty else pd.to_numeric(d.quality, errors="coerce").mean(),
                        completed=np.nan if (b == "hugsim" or d.empty) else d.completed.sum(), zero=int((x <= 0).sum())))
    if all(arm in W[b] and W[b][arm].notna().all() for b in W):
        m, lo, hi = overall(arm)
        out.append(dict(arm=arm, benchmark="overall", n=200, mean=m, ci_lo=lo, ci_hi=hi))
summary = pd.DataFrame(out)
summary.to_csv(OUT / "summary.csv", index=False)


# 2) paired comparisons
def scenes(b, d):
    """The 100 HUGSIM tests come from 32 scenes, so signs are flipped per scene; each Bench2Drive route is independent."""
    return cl.loc[d.index].to_numpy() if b == "hugsim" else None


def signed_rank(d, groups=None, draws=400_000):
    """The same sign-flip test, with the differences replaced by signed ranks (zero differences left out)."""
    d = pd.Series(d); keep = d.abs() > 1e-9; v = np.sign(d[keep]) * d[keep].abs().rank()
    return flip(v.to_numpy(), draws, None if groups is None else np.asarray(groups)[keep.to_numpy()])


def pair(b, a, r, kind):
    d = (W[b][a] - W[b][r]).dropna()
    lo, hi = boot(d)
    nz = d[d.abs() > 1e-9]
    q = dict(kind=kind, benchmark=b, arm=a, ref=r, n=len(d), mean_arm=W[b][a].loc[d.index].mean(), mean_ref=W[b][r].loc[d.index].mean(),
             diff=d.mean(), ci_lo=lo, ci_hi=hi, sd=d.std(), better=int((d > 1e-9).sum()), same=int((d.abs() <= 1e-9).sum()),
             worse=int((d < -1e-9).sum()), p_flip=flip(d, groups=scenes(b, d)), p_flip_test=flip(d), p_wilcoxon=wilcoxon(nz).pvalue if len(nz) else 1.0)
    if b == "hugsim":
        q["ci_lo_scene"], q["ci_hi_scene"] = boot(d, cl.loc[d.index])
    if r != "drivor_mean":
        sa, sr = S[b][a].loc[d.index], S[b][r].loc[d.index]
        u, v = int(((sa == 1) & (sr == 0)).sum()), int(((sa == 0) & (sr == 1)).sum())
        q.update(solved_arm=int(sa.sum()), solved_ref=int(sr.sum()), solved_only_arm=u, solved_only_ref=v,
                 p_mcnemar=binomtest(u, u + v).pvalue if u + v else 1.0)
    return q


P = []
for b in ("b2d", "hugsim"):
    # exam 1 (driver): models against each other, and against DrivoR (mean of its runs)
    for x, y in (("driver_sol", "driver_opus"), ("driver_sol", "driver_deepseek"), ("driver_opus", "driver_deepseek")):
        P.append(pair(b, x, y, "driver: model vs model"))
    for x in ("driver_sol", "driver_opus", "driver_deepseek", "driver_sol_high", "driver_opus_high"):
        P.append(pair(b, x, "drivor_mean", "driver vs DrivoR mean"))
    for x in ("driver_sol", "driver_opus"):
        P.append(pair(b, x, x + "_high", "driver: medium vs high"))
    # exams 2 and 3: against their own DrivoR run, and against the mean baseline
    for r in arms[arms.role.isin(["critic", "engineer"])].itertuples():
        if r.arm not in W[b] or W[b][r.arm].dropna().empty:
            continue
        P.append(pair(b, r.arm, r.own_native, f"{r.role} vs own DrivoR run"))
        if W[b][r.arm].notna().all():
            P.append(pair(b, r.arm, "drivor_mean", f"{r.role} vs DrivoR mean"))
    # same model in another role
    for m in ("sol", "opus", "deepseek"):
        P.append(pair(b, f"critic_{m}", f"driver_{m}", "same model: critic vs driver"))
        if m != "deepseek":
            P.append(pair(b, f"engineer_{m}", f"driver_{m}", "same model: engineer vs driver"))
            P.append(pair(b, f"engineer_{m}", f"critic_{m}", "same model: engineer vs critic"))
    for x, y in (("critic_sol", "critic_opus"), ("critic_sol", "critic_deepseek"), ("critic_opus", "critic_deepseek"), ("engineer_sol", "engineer_opus")):
        P.append(pair(b, x, y, "same role: model vs model"))
paired = pd.DataFrame(P)
# Holm: the 6 main comparisons of exam 2 and the 8 main comparisons of exam 3 are corrected together; the correction within each exam is also given
main = arms[(arms.main == 1)].arm
own = paired.kind.str.contains("vs own DrivoR run") & paired.arm.isin(main)
for i in paired.index[own]:                     # these 14 decide significance: 10 million draws
    b = paired.benchmark[i]; d = (W[b][paired.arm[i]] - W[b][paired.ref[i]]).dropna(); g = scenes(b, d)
    paired.loc[i, "p_flip_test"] = flip(d, 10_000_000)                       # each test flipped on its own
    paired.loc[i, "p_flip"] = flip(d, 10_000_000, g) if g is not None else paired.p_flip_test[i]   # main test: on HUGSIM flipped per scene
    paired.loc[i, "p_rank"] = signed_rank(d, g, 2_000_000)
paired["p_holm_all"] = np.nan                  # main test: sign-flip test of the mean difference
paired.loc[own, "p_holm_all"] = holm(paired.loc[own, "p_flip"])
for c in ("test", "rank"):                     # checks: each test flipped on its own regardless of scene; signed ranks flipped per scene
    paired[f"p_holm_{c}"] = np.nan
    paired.loc[own, f"p_holm_{c}"] = holm(paired.loc[own, "p_flip_test" if c == "test" else "p_rank"])
paired["p_holm_within_exam"] = np.nan
for role in ("critic", "engineer"):
    k = own & paired.arm.str.startswith(role)
    paired.loc[k, "p_holm_within_exam"] = holm(paired.loc[k, "p_flip"])
for kd, pre in (("driver: model vs model", "driver"), ("same role: model vs model", "critic")):
    k = paired.kind.eq(kd) & paired.arm.str.startswith(pre)
    paired.loc[k, "p_holm_within_exam"] = holm(paired.loc[k, "p_flip"])
paired.to_csv(OUT / "paired.csv", index=False)

# 3) scores by group
G = []
for b, col in (("b2d", "group"), ("hugsim", "group"), ("hugsim", "mode"), ("hugsim", "dataset")):
    key = tests[tests.benchmark == b].set_index("route")[col]
    for arm in W[b].columns:
        x = W[b][arm].dropna()
        for g, i in x.groupby(key.loc[x.index]).groups.items():
            lo, hi = boot(x.loc[i])
            G.append(dict(benchmark=b, split=col, group=g, arm=arm, n=len(i), mean=x.loc[i].mean(), ci_lo=lo, ci_hi=hi,
                          solved=S[b][arm].loc[i].sum()))
groups = pd.DataFrame(G)
groups.to_csv(OUT / "groups.csv", index=False)

# differences by group (against the DrivoR mean)
G = []
for b, col in (("b2d", "group"), ("hugsim", "group"), ("hugsim", "mode"), ("hugsim", "dataset")):
    key = tests[tests.benchmark == b].set_index("route")[col]
    for arm in [a for a in W[b].columns if not a.startswith("drivor")]:
        d = (W[b][arm] - W[b]["drivor_mean"]).dropna()
        for g, i in d.groupby(key.loc[d.index]).groups.items():
            lo, hi = boot(d.loc[i])
            G.append(dict(benchmark=b, split=col, group=g, arm=arm, n=len(i), diff=d.loc[i].mean(), ci_lo=lo, ci_hi=hi))
pd.DataFrame(G).to_csv(OUT / "group_diffs.csv", index=False)

# 4) which tests nobody solved
main_arms = [a for a in arms[arms.main == 1].arm]
U = []
for b in ("b2d", "hugsim"):
    s = S[b]
    sets = {"DrivoR, any run": [a for a in main_arms if a.startswith("drivor")], "driver": ["driver_sol", "driver_opus", "driver_deepseek"],
            "critic": ["critic_sol", "critic_opus", "critic_deepseek"],
            "engineer": ["engineer_sol", "engineer_opus", "engineer_sol_high", "engineer_opus_high"]}
    sets["any agent"] = sets["driver"] + sets["critic"] + sets["engineer"]
    sets["any system"] = sets["any agent"] + sets["DrivoR, any run"]
    for k, v in sets.items():
        any_ = s[v].max(axis=1)
        all_ = s[v].min(axis=1)
        U.append(dict(benchmark=b, who=k, arms=len(v), solved_by_any=int(any_.sum()), solved_by_all=int(all_.sum()), unsolved=int((any_ == 0).sum())))
pd.DataFrame(U).to_csv(OUT / "solved_union.csv", index=False)
M = []
for b in ("b2d", "hugsim"):
    d = S[b][[a for a in main_arms if a in S[b]]].copy()
    d.insert(0, "n_solved", d.sum(axis=1))
    d.insert(0, "group", tests[tests.benchmark == b].set_index("route").group)
    d.insert(0, "benchmark", b)
    M.append(d.reset_index())
pd.concat(M).to_csv(OUT / "solved_matrix.csv", index=False)

# 5) model thinking time and simulated time
T = []
for (arm, b), d in L.groupby(["arm", "benchmark"]):
    if arm.startswith("drivor") or d.model_s.isna().all():
        continue
    d = d.dropna(subset=["model_s", "sim_s"])
    T.append(dict(arm=arm, benchmark=b, n=len(d), calls_per_test=d.calls.mean(), s_per_call=d.model_s.sum() / d.calls.sum(),
                  model_s_per_test=d.model_s.mean(), sim_s_per_test=d.sim_s.mean(), thinking_over_driving=d.model_s.sum() / d.sim_s.sum(),
                  tokens_in_per_test=d.tokens_in.mean(), tokens_out_per_test=d.tokens_out.mean(),
                  tokens_in_total=d.tokens_in.sum(), tokens_out_total=d.tokens_out.sum()))
pd.DataFrame(T).to_csv(OUT / "thinking_time.csv", index=False)

# 6) the gap between models narrows with the role
R = []
for b in ("b2d", "hugsim"):
    for role in ("driver", "critic"):
        v = np.array([W[b][f"{role}_{m}"].mean() for m in ("sol", "opus", "deepseek")])
        rng = np.random.default_rng(SEED)
        i = rng.integers(0, 100, (B, 100))
        X = np.stack([W[b][f"{role}_{m}"].to_numpy() for m in ("sol", "opus", "deepseek")])
        m = X[:, i].mean(2)
        sp = m.max(0) - m.min(0)
        R.append(dict(benchmark=b, role=role, models=3, best=v.max(), worst=v.min(), spread=v.max() - v.min(), ci_lo=np.percentile(sp, 2.5), ci_hi=np.percentile(sp, 97.5)))
pd.DataFrame(R).to_csv(OUT / "model_spread.csv", index=False)

# 7) complementarity: per route the higher of the two scores, compared with "the higher of two DrivoR runs"
C = []
for b in ("b2d", "hugsim"):
    w = W[b]
    nn = [(x, y) for k, x in enumerate(NAT[b]) for y in NAT[b][k + 1:]]
    null = np.mean([w[[x, y]].max(axis=1).mean() for x, y in nn])
    for arm in ("driver_sol", "driver_opus", "driver_deepseek", "critic_sol", "critic_opus", "critic_deepseek", "engineer_sol", "engineer_opus"):
        best = np.mean([w[[arm, x]].max(axis=1).mean() for x in NAT[b]])
        C.append(dict(benchmark=b, arm=arm, best_of_arm_and_drivor=best, best_of_two_drivor_runs=null, drivor_mean=w.drivor_mean.mean(), arm_mean=w[arm].mean()))
pd.DataFrame(C).to_csv(OUT / "complementarity.csv", index=False)

# 8) variation between DrivoR reruns
Q = []
for b in ("b2d", "hugsim"):
    names = [f"drivor_{x}" for x in "abcde"]
    for k, x in enumerate(names):
        for y in names[k + 1:]:
            d = W[b][x] - W[b][y]
            Q.append(dict(benchmark=b, run_a=x, run_b=y, identical=int((d.abs() < 1e-6).sum()), mean_diff=d.mean(), sd=d.std(), max_abs=d.abs().max()))
pd.DataFrame(Q).to_csv(OUT / "drivor_repeats.csv", index=False)
# 9) paired differences in the overall mark (200 tests): stratified bootstrap, 100 tests from each benchmark
def overall_pair(a, r):
    x, y = (W["b2d"][a] - W["b2d"][r]).to_numpy(), (W["hugsim"][a] - W["hugsim"][r]).to_numpy()
    rng = np.random.default_rng(SEED)
    m = (x[rng.integers(0, 100, (B, 100))].mean(1) + y[rng.integers(0, 100, (B, 100))].mean(1)) / 2
    z = np.concatenate([x, y])
    nz = z[np.abs(z) > 1e-9]
    return dict(arm=a, ref=r, n=200, mean_arm=(W["b2d"][a].mean() + W["hugsim"][a].mean()) / 2, mean_ref=(W["b2d"][r].mean() + W["hugsim"][r].mean()) / 2,
                diff=z.mean(), ci_lo=np.percentile(m, 2.5), ci_hi=np.percentile(m, 97.5), better=int((z > 1e-9).sum()),
                same=int((np.abs(z) <= 1e-9).sum()), worse=int((z < -1e-9).sum()), p_flip=flip(z), p_wilcoxon=wilcoxon(nz).pvalue)


full = [a for a in arms.arm if all(a in W[b] and W[b][a].notna().all() for b in W) and not a.startswith("drivor")]
O = [overall_pair(a, "drivor_mean") for a in full]
for m in ("sol", "opus", "deepseek"):
    O.append(overall_pair(f"critic_{m}", f"driver_{m}"))
    if m != "deepseek":
        O += [overall_pair(f"engineer_{m}", f"driver_{m}"), overall_pair(f"engineer_{m}", f"critic_{m}")]
for role in ("driver", "critic"):
    O += [overall_pair(f"{role}_sol", f"{role}_opus"), overall_pair(f"{role}_sol", f"{role}_deepseek"), overall_pair(f"{role}_opus", f"{role}_deepseek")]
O.append(overall_pair("engineer_sol", "engineer_opus"))
O += [overall_pair(r.arm, r.own_native) for r in arms[arms.own_native.ne("") & arms.main.eq(1)].itertuples()]      # the DrivoR run with the same protocol
O += [overall_pair(f"driver_{m}_high", f"driver_{m}") for m in ("sol", "opus")]
pd.DataFrame(O).to_csv(OUT / "overall_diffs.csv", index=False)

# 10) gap between models: as driver minus as critic (computed within the same resamples); also for the overall mark
R = []
for b in ("b2d", "hugsim", "overall"):
    rng = np.random.default_rng(SEED)
    i, j = rng.integers(0, 100, (B, 100)), rng.integers(0, 100, (B, 100))

    def means(arm):
        if b == "overall":
            return (W["b2d"][arm].to_numpy()[i].mean(1) + W["hugsim"][arm].to_numpy()[j].mean(1)) / 2, (W["b2d"][arm].mean() + W["hugsim"][arm].mean()) / 2
        return W[b][arm].to_numpy()[i].mean(1), W[b][arm].mean()

    sp, pt = {}, {}
    for role, ms in (("driver", ("sol", "opus", "deepseek")), ("critic", ("sol", "opus", "deepseek")), ("driver, two models", ("sol", "opus")), ("engineer, two models", ("sol", "opus"))):
        v = [means(f"{role.split(',')[0]}_{m}") for m in ms]
        x = np.stack([q[0] for q in v])
        sp[role], pt[role] = x.max(0) - x.min(0), max(q[1] for q in v) - min(q[1] for q in v)
        R.append(dict(benchmark=b, what=f"spread: {role}", value=pt[role], ci_lo=np.percentile(sp[role], 2.5), ci_hi=np.percentile(sp[role], 97.5)))
    for x, y in (("driver", "critic"), ("driver, two models", "engineer, two models")):
        d = sp[x] - sp[y]
        R.append(dict(benchmark=b, what=f"spread: {x} minus {y}", value=pt[x] - pt[y], ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
pd.DataFrame(R).to_csv(OUT / "spread_by_role.csv", index=False)

# 11) how many decisions the model makes in each test (HUGSIM by scenario type, B2D by scenario group)
key = {b: tests[tests.benchmark == b].set_index("route")["mode" if b == "hugsim" else "group"] for b in W}
D = L[L.arm.str.startswith(("driver", "critic_d", "critic_g", "engineer"))].copy()
D["kind"] = [key[b].loc[r] for b, r in zip(D.benchmark, D.route)]
D.groupby(["benchmark", "kind", "arm"]).agg(n=("route", "size"), calls_median=("calls", "median"), sim_s_median=("sim_s", "median"), score_mean=("score", "mean")).reset_index().to_csv(OUT / "decisions_by_kind.csv", index=False)

# 12) the score difference split into "got further" and "drove better": score = progress * quality / 100, averaged over the two orders
Z = []
for b in ("b2d", "hugsim"):
    for r in arms[arms.main == 1].itertuples():
        if r.role == "specialist" or PR[b][r.arm].isna().any():
            continue
        refs = [r.own_native] if r.own_native else [a for a in NAT[b] if PR[b][a].notna().all()]
        refs = [a for a in refs if PR[b][a].notna().all()]
        if not refs:
            continue
        pg, ql = [], []
        for a in refs:
            p1, p0, s1, s0 = PR[b][r.arm], PR[b][a], W[b][r.arm], W[b][a]
            # when one side has zero progress its quality is undefined: use the other side's quality, so the whole difference counts as progress
            q1, q0 = (100 * s1 / p1).where(p1 > 0), (100 * s0 / p0).where(p0 > 0)
            q1, q0 = q1.fillna(q0).fillna(0), q0.fillna(q1).fillna(0)
            pg.append((p1 - p0) * (q1 + q0) / 200)
            ql.append((q1 - q0) * (p1 + p0) / 200)
        pg, ql = sum(pg) / len(pg), sum(ql) / len(ql)
        for nm, x in (("progress", pg), ("quality", ql), ("total", pg + ql)):
            lo, hi = boot(x)
            Z.append(dict(benchmark=b, arm=r.arm, ref=r.own_native or "mean over DrivoR runs", part=nm, value=x.mean(), ci_lo=lo, ci_hi=hi))
pd.DataFrame(Z).to_csv(OUT / "gain_decomposition.csv", index=False)

# 13) who fails on the same tests: Spearman correlation of per-test scores
K = []
for b in W:
    cols = [a for a in full if arms.set_index("arm").main[a] == 1]
    for a in cols:
        K.append(dict(benchmark=b, arm=a, with_drivor_mean=W[b][a].corr(W[b].drivor_mean, method="spearman"),
                      with_other_models_same_role=np.mean([W[b][a].corr(W[b][c], method="spearman") for c in cols if c != a and c.split("_")[0] == a.split("_")[0] and c.count("_") == a.count("_")] or [np.nan])))
    K.append(dict(benchmark=b, arm="two DrivoR runs", with_drivor_mean=np.mean([W[b][x].corr(W[b][y], method="spearman") for k, x in enumerate(NAT[b]) for y in NAT[b][k + 1:]])))
pd.DataFrame(K).to_csv(OUT / "score_correlation.csv", index=False)


# 14) B2D infractions: on how many of the 100 routes each happened at least once (the DrivoR-only runs of H3 did not export these columns)
EV = dict(vehicle="collisions_vehicle", pedestrian="collisions_pedestrian", layout="collisions_layout", red_light="red_light", stop_sign="stop_infraction",
          off_lane="outside_route_lanes", emergency="yield_emergency_vehicle_infractions", scenario_timeout="scenario_timeouts", off_route="route_dev", blocked="vehicle_blocked")
src = [(name1[("main" if g == "main" else "high", m)], d) for (g, m), d in h1b[h1b.route_set == "shared100"].groupby(["group", "model"])]
src += [(name2[a], d) for a, d in h2b.groupby("arm") if a in name2]
for r, d in h3b.groupby(["condition", "arm"]):
    a = nat3.get(r[0]) if r[1] == "native" else har3[r[0]]
    if a and d.collisions_vehicle.notna().all():
        src.append((a, d))
V = []
for a, d in src:
    k = dict(arm=a, n=len(d))
    k.update({e: int((d[c] > 0).sum()) for e, c in EV.items()})
    k["any_collision"] = int(((d.collisions_vehicle + d.collisions_pedestrian + d.collisions_layout) > 0).sum())
    sc = d[d[EV["vehicle"]].notna() & (~d.termination.fillna("").eq("unscored") if "termination" in d else True)]
    pen = sc[[c for e, c in EV.items() if e != "blocked"]].fillna(0).sum(axis=1)
    done = sc.route_completed if "route_completed" in sc else (sc.ended == "completed")
    done = done.fillna(0).astype(int)
    k["scored"] = len(sc)
    k["no_penalty"] = int((pen == 0).sum())
    k["no_event"] = int(((pen == 0) & (sc[EV["blocked"]].fillna(0) == 0)).sum())
    k["unfinished_no_penalty"] = int(((pen == 0) & (done == 0)).sum())
    V.append(k)
pd.DataFrame(V).sort_values("arm").to_csv(OUT / "b2d_events.csv", index=False)
# How the routes ended. blocked is the evaluator's own 60 s rule; stall_rule is the standstill rule added by the exam (early end, only in H2);
# time_limit is the 200 s of simulated time; real_time is the real-time limits of 180 s per decision and 1 h per route (drivers only).
E = []
for a, d in src:
    if "termination" in d:
        t = d.termination.fillna("unscored")
        c = dict(completed=(t == "Completed").sum(), blocked=(t == "Failed - Agent got blocked").sum(), stall_rule=0, time_limit=(t == "Failed - TickRuntime").sum(),
                 decision_timeout=(t == "Failed - decision timeout").sum(), wall_clock=(t == "Failed - Agent crashed").sum(), other=(t == "unscored").sum())
    elif "ended" in d:
        early = (d.ended == "time_or_stall") & (d.sim_s < 199)
        c = dict(completed=(d.ended == "completed").sum(), blocked=(d.ended == "blocked").sum(), stall_rule=early.sum(), time_limit=((d.ended == "time_or_stall") & ~early).sum(),
                 decision_timeout=0, wall_clock=0, other=(d.ended == "other_failure").sum())
    else:
        dn, bl, full_t = d.route_completed.astype(bool), d.vehicle_blocked > 0, d.steps >= np.where(d.effort == "high", 798, 3990)
        assert not (~dn & ~bl & ~full_t).any(), a
        c = dict(completed=dn.sum(), blocked=(bl & ~dn).sum(), stall_rule=0, time_limit=(~dn & ~bl).sum(), decision_timeout=0, wall_clock=0, other=0)
    E.append(dict(arm=a, n=len(d), **{k: int(v) for k, v in c.items()}))
    assert sum(c.values()) == len(d) == 100, (a, c)
pd.DataFrame(E).sort_values("arm").to_csv(OUT / "b2d_endings.csv", index=False)

# 15) HUGSIM sub-scores (H3 did not export them, only the total and route completion)
H = []
for (g, m), d in h1h.groupby(["group", "model"]):
    H.append(dict(arm=name1[("main" if g == "main" else "high", m)], n=len(d), rc=100 * d.rc.mean(), nc=100 * d.nc.mean(), dac=100 * d.dac.mean(), ttc=100 * d.ttc.mean(), comfort=100 * d.c.mean(), pdms=100 * d.pdms.mean()))
for a, d in h2h.groupby("arm"):
    if a in name2:
        H.append(dict(arm=name2[a], n=len(d), rc=100 * d.rc.mean(), nc=100 * d.nc.mean(), dac=100 * d.dac.mean(), ttc=100 * d.ttc.mean(), comfort=100 * d.comfort.mean(), pdms=100 * d.pdms.mean()))
pd.DataFrame(H).sort_values("arm").to_csv(OUT / "hugsim_components.csv", index=False)

print("Written:", ", ".join(sorted(p.name for p in OUT.glob("*.csv"))))
