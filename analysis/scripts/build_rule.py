#!/usr/bin/env python3
"""Control experiment: DrivoR plus a simple rule that brakes for the car ahead (no large model). Puts its per-test scores through the paper's analysis and writes out/rule_*.csv.
The input is runs_exam.csv exported by the control experiment (one row per run); intervals and tests use the same methods as the other comparisons of the paper: paired differences, 10,000 bootstrap resamples (seed 0), two-sided sign-flip test of the mean difference (on HUGSIM whole scenes are flipped).
Run build_paper_data.py first. Usage: build_rule.py [runs_exam.csv] [output folder]"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE.parent / "out", HERE.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "inputs/control/runs_exam.csv"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
SEED, B = 0, 10_000
RULES = ["rule_image", "rule_true"]
OWN = {"critic_sol": "drivor_a", "critic_opus": "drivor_a", "critic_deepseek": "drivor_b", "engineer_sol": "drivor_e", "engineer_opus": "drivor_e",      # each system is compared with the DrivoR run of the same protocol
       "rule_image": "drivor_b", "rule_true": "drivor_b"}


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


def boot2(x, y):
    """Resample the two simulators separately, then average the two means (as for the overall mark)."""
    rng = np.random.default_rng(SEED)
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x[rng.integers(0, len(x), (B, len(x)))].mean(1) + y[rng.integers(0, len(y), (B, len(y)))].mean(1)) / 2
    return np.percentile(m, [2.5, 97.5])


def flip(d, draws=1_000_000, groups=None):
    """As in build_paper_data.py: on HUGSIM, groups gives the scenes, and the tests of one scene are flipped together."""
    d = np.asarray(d, float)
    n, obs = len(d), abs(d.mean())
    x = d if groups is None else pd.Series(d).groupby(np.asarray(groups)).sum().to_numpy()
    nz = x[np.abs(x) > 1e-9]
    rng, k, done = np.random.default_rng(SEED), 0, 0
    while done < draws:
        m = min(20_000, draws - done)
        k += int((np.abs((rng.integers(0, 2, (m, len(nz)), dtype=np.int8) * 2 - 1) @ nz) / n >= obs - 1e-12).sum())
        done += m
    return (k + 1) / (draws + 1)


tests = pd.read_csv(OUT / "tests.csv", dtype={"route": str})
paper = pd.read_csv(OUT / "tests_long.csv", dtype={"route": str})
runs = pd.read_csv(SRC, dtype={"route": str})
runs["arm"] = "rule_" + runs.version
if runs.params_sha256.nunique() != 1:
    raise SystemExit(f"More than one parameter set was used: {runs.params_sha256.unique()}")
count = runs.groupby(["benchmark", "arm"]).route.nunique()
print(SRC, "\n", count.to_string())
assert not runs.duplicated(["benchmark", "arm", "route"]).any()
known = set(zip(tests.benchmark, tests.route))
assert set(zip(runs.benchmark, runs.route)) <= known, "some tests are not in the exam"
runs["solved"] = np.where(runs.benchmark == "b2d", runs.score >= 100 - 1e-6, runs.score >= 90).astype(int)
keep = [c for c in ["arm", "benchmark", "route", "score", "progress", "quality", "solved", "sim_s", "steps", "steps_with_vehicle_ahead", "steps_limited", "first_limited_s", "status", "infractions", "no_collision", "drivable_area", "time_to_collision", "comfort", "score_realized"] if c in runs]
runs[keep].to_csv(DST / "rule_runs.csv", index=False)

S = pd.concat([paper[["arm", "benchmark", "route", "score", "solved"]], runs[["arm", "benchmark", "route", "score", "solved"]]])
W = {b: g.pivot(index="route", columns="arm", values="score") for b, g in S.groupby("benchmark")}
W["b2d"]["drivor_mean"] = W["b2d"][[f"drivor_{x}" for x in "abcde"]].mean(axis=1)
W["hugsim"]["drivor_mean"] = W["hugsim"][["drivor_a", "drivor_b", "drivor_d"]].mean(axis=1)          # as in the paper: of the three nearly identical runs only one counts
info = {b: g.set_index("route") for b, g in tests.groupby("benchmark")}
slow = info["hugsim"]["mode"].isin(["medium_01", "medium_02"])
assert slow.sum() == 22 and len(slow) == 100
SUB = {"hugsim": {"all": slow.index, "slow": slow.index[slow], "other": slow.index[~slow]}, "b2d": {"all": info["b2d"].index}}
for t in sorted(info["hugsim"]["mode"].unique()):
    SUB["hugsim"][t] = slow.index[info["hugsim"]["mode"] == t]
for t in sorted(info["b2d"]["group"].unique()):
    SUB["b2d"][t] = info["b2d"].index[info["b2d"]["group"] == t]

R = []
pairs = [(a, r, "own round") for a, r in OWN.items()] + [(a, "drivor_mean", "DrivoR mean") for a in RULES] + [(a, r, "agent minus rule") for a in OWN if a not in RULES for r in RULES] + [("rule_true", "rule_image", "true minus image")]
for b, w in W.items():
    for a, r, kind in pairs:
        if a not in w or r not in w:
            continue
        d = (w[a] - w[r]).dropna()
        for s, idx in SUB[b].items():
            x = d[d.index.isin(idx)]
            if len(x) != len(idx):          # subsets that are not complete yet are skipped
                continue
            lo, hi = boot(x)
            row = dict(benchmark=b, subset=s, kind=kind, arm=a, ref=r, n=len(x), mean_arm=w[a][x.index].mean(), mean_ref=w[r][x.index].mean(), diff=x.mean(), ci_lo=lo, ci_hi=hi, sd=x.std(ddof=1),
                       better=int((x > 1e-9).sum()), same=int((x.abs() <= 1e-9).sum()), worse=int((x < -1e-9).sum()), p_flip=flip(x, groups=info[b].loc[x.index, "cluster"] if b == "hugsim" else None) if s in ("all", "slow", "other") or (s == "extreme_01" and kind == "own round") else np.nan)
            if b == "hugsim":
                row["ci_lo_scene"], row["ci_hi_scene"] = boot(x, info[b].loc[x.index, "cluster"])
            R.append(row)
R = pd.DataFrame(R)
R.to_csv(DST / "rule_compare.csv", index=False)
R[R.kind == "own round"].drop(columns="kind").to_csv(DST / "rule_diffs.csv", index=False)          # the figure uses this one

# overall mark (mean of the two simulators): the rule's own mark, and the difference between each system and the rule
O = []
if all(set(RULES) <= set(w.columns) and w[RULES].notna().all().all() for w in W.values()):
    X, Y = W["b2d"], W["hugsim"]
    for a in RULES:
        lo, hi = boot2(X[a], Y[a]); O.append(dict(kind="mark", arm=a, ref="", value=(X[a].mean() + Y[a].mean()) / 2, ci_lo=lo, ci_hi=hi))
    for a, r, kind in pairs:
        lo, hi = boot2(X[a] - X[r], Y[a] - Y[r]); O.append(dict(kind=kind, arm=a, ref=r, value=((X[a] - X[r]).mean() + (Y[a] - Y[r]).mean()) / 2, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(O).to_csv(DST / "rule_overall.csv", index=False)
    Z = runs.groupby(["benchmark", "arm"]).agg(n=("route", "size"), mean=("score", "mean"), ci_lo=("score", lambda x: boot(x)[0]), ci_hi=("score", lambda x: boot(x)[1]), solved=("solved", "sum")).reset_index(); Z.to_csv(DST / "rule_summary.csv", index=False); print(Z.round(2).to_string())

# what share of the agents' gain the rule reaches (ratio of the two mean gains; tests resampled together)
H, Q = W["hugsim"], []
for rule in [r for r in RULES if r in H and H[r].notna().all()]:
    for a, ref in OWN.items():
        if a in RULES:
            continue
        for s in ("all", "slow", "other"):
            idx = SUB["hugsim"][s]
            g, c = (H[rule] - H["drivor_b"]).loc[idx].to_numpy(), (H[a] - H[ref]).loc[idx].to_numpy()
            i = np.random.default_rng(SEED).integers(0, len(idx), (B, len(idx)))
            lo, hi = np.percentile((c - g)[i].mean(1), [2.5, 97.5])
            Q.append(dict(rule=rule, arm=a, subset=s, n=len(idx), gain_rule=g.mean(), gain_agent=c.mean(), share=g.mean() / c.mean(), agent_minus_rule=(c - g).mean(), ci_lo=lo, ci_hi=hi))
pd.DataFrame(Q).to_csv(DST / "rule_share.csv", index=False)
show = R[(R.subset.isin(["all", "slow", "other"])) & (R.kind != "own round") | (R.kind == "own round") & R.arm.isin(RULES)]
print(show[["benchmark", "subset", "kind", "arm", "ref", "n", "mean_arm", "mean_ref", "diff", "ci_lo", "ci_hi", "better", "same", "worse", "p_flip"]].round(3).to_string(index=False))
print(pd.DataFrame(O).round(2).to_string(index=False) if O else "overall mark: not complete yet", "\n", pd.DataFrame(Q).round(2).to_string(index=False))
