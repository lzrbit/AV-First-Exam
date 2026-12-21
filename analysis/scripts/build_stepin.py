#!/usr/bin/env python3
"""On which tests the agents step in: the share of DrivoR's first-choice plans that the DeepSeek scorer rejects, and the share of steps in which the system orchestrated by Sol does not drive DrivoR's plan, by test type and by test difficulty. Run build_paper_data.py first.
Each test gets its own share first; then the shares are averaged over tests (long tests do not weigh more).
On Bench2Drive, seven in ten of the scorer's reviews happen while the car stands still (below 0.1 m/s), when it mostly accepts, so the share while the car moves is computed as well; the HUGSIM records have no speed, so there the two cannot be told apart.
More than half of the departures of the Sol-orchestrated system from DrivoR's plan are stops (hold), so the share without stops is computed as well.
The other scorers have no rejection records; the system orchestrated by Opus changes DrivoR's plan at every step, so its share is always 100% and it is left out of the comparison."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE.parent / "out", HERE.parent
SEED, B = 0, 10_000
T = pd.read_csv(OUT / "tests.csv", dtype={"route": str}); T["type"] = T.group.where(T.benchmark == "b2d", T["mode"])
L = pd.read_csv(OUT / "tests_long.csv", dtype={"route": str})
M = []
for b, rounds in (("b2d", "abcde"), ("hugsim", "abd")):
    w = L[L.benchmark == b].pivot(index="route", columns="arm", values="score")
    M.append(w[[f"drivor_{x}" for x in rounds]].mean(axis=1).rename("drivor").reset_index().assign(benchmark=b))
T = T.merge(pd.concat(M), on=["benchmark", "route"])

d = pd.read_csv(ROOT / "inputs/h2/decisions.csv", dtype={"route": str}); d = d[d.arm == "deepseek_high"]
d["share"] = 100.0 * (1 - d.accepted)
first4 = d[d.sim_s < 4].groupby(["benchmark", "route"]).share.mean().rename("first_4s")
assert d[d.benchmark == "b2d"].speed_mps.notna().all() and d[d.benchmark == "hugsim"].speed_mps.isna().all()
mv = d[d.speed_mps >= .1].groupby(["benchmark", "route"]).share.agg(share_moving="mean", n_moving="size")      # Bench2Drive only
a = d.groupby(["benchmark", "route"]).share.agg(share="mean", n="size").join(first4).join(mv).reset_index().assign(arm="critic_deepseek")
s = pd.read_csv(ROOT / "inputs/h3/leg_log_stats.csv", dtype={"route": str})
s = s[(s.arm == "harness") & (s["round"] == "gpt_medium")].assign(benchmark=lambda x: x.benchmark.str.lower())
e = s.assign(share=100 * (1 - s.native_outputs / s.steps), share_nohold=100 * (1 - (s.native_outputs + s.hold_outputs) / s.steps), n=s.steps, arm="engineer_sol")[["benchmark", "route", "share", "share_nohold", "n", "arm"]]
P = pd.concat([a, e]).merge(T[["benchmark", "route", "type", "cluster", "drivor"]], on=["benchmark", "route"])
assert (P.groupby(["arm", "benchmark"]).size() == 100).all()
P.to_csv(OUT / "stepin_by_test.csv", index=False)
G = P.groupby(["arm", "benchmark", "type"]).agg(n=("share", "size"), share=("share", "mean"), share_moving=("share_moving", "mean"), share_nohold=("share_nohold", "mean"), drivor=("drivor", "mean")).reset_index(); G.to_csv(OUT / "stepin_by_type.csv", index=False)
print(G.pivot(index=["benchmark", "type", "n", "drivor"], columns="arm", values="share").round(1).to_string())


def rank_corr(x, y):
    return np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1]


R = []
for (arm, b), q in P.groupby(["arm", "benchmark"]):
    for what in ("share", "first_4s", "share_moving", "share_nohold"):
        if q[what].isna().all():
            continue
        assert q[what].notna().all(), (arm, b, what)
        x, y, rng = q[what].to_numpy(), q.drivor.to_numpy(), np.random.default_rng(SEED)
        bs = [rank_corr(x[i], y[i]) for i in rng.integers(0, len(x), (B, len(x)))]
        groups = [np.flatnonzero(q.cluster == c) for c in sorted(q.cluster.unique())]      # on HUGSIM, also resample whole scenes
        rng = np.random.default_rng(SEED)
        sc = [rank_corr(x[j], y[j]) for j in (np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(B))] if b == "hugsim" else [np.nan]
        weak, strong = q.drivor < 20, q.drivor >= 90
        R.append(dict(arm=arm, benchmark=b, what=what, rho=rank_corr(x, y), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), ci_lo_scene=np.percentile(sc, 2.5), ci_hi_scene=np.percentile(sc, 97.5),
                      n_weak=int(weak.sum()), share_weak=x[weak].mean(), n_strong=int(strong.sum()), share_strong=x[strong].mean()))
R = pd.DataFrame(R); R.to_csv(OUT / "stepin_corr.csv", index=False); print(R.round(2).to_string())
# does the scorer reject more in the first seconds of a run
Z = d.assign(part=pd.cut(d.sim_s, [-.1, 1, 2, 4, 10, 50, 201], labels=["0-1", "1-2", "2-4", "4-10", "10-50", "50+"])).groupby(["benchmark", "part"], observed=True).share.agg(["mean", "size"]).reset_index()
Z.to_csv(OUT / "stepin_by_time.csv", index=False); print(Z.round(1).to_string())
# do tests with more stepping in gain more: rank correlation of the share with "the difference to the DrivoR run of the same protocol"
W = L.pivot(index=["benchmark", "route"], columns="arm", values="score"); K = []
for arm, ref in (("critic_deepseek", "drivor_b"), ("engineer_sol", "drivor_e")):
    for b in ("b2d", "hugsim"):
        q = P[(P.arm == arm) & (P.benchmark == b)]; x = q.share.to_numpy(); y = (W[arm] - W[ref]).loc[b].reindex(q.route).to_numpy()
        bs = [rank_corr(x[i], y[i]) for i in np.random.default_rng(SEED).integers(0, len(x), (B, len(x)))]
        K.append(dict(arm=arm, benchmark=b, ref=ref, rho=rank_corr(x, y), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
K = pd.DataFrame(K); K.to_csv(OUT / "stepin_gain.csv", index=False); print(K.round(2).to_string())
