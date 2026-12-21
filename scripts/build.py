#!/usr/bin/env python3
"""Compute the leaderboard and write it into website.json and README.md.

    python3 scripts/build.py            # write website.json and the marked parts of README.md
    python3 scripts/build.py --check    # change nothing, fail if one of them is out of date

Input: results/ (test list and one score file per run) and data/ (names, to-do list, news).
The website reads website.json from the main branch, so a push updates it within a few minutes.
The only dependency is NumPy.

Statistics, the same as in the paper:
  overall mark        mean score of all 200 tests (100 per simulator)
  95% interval        bootstrap over tests, 10,000 resamples within each simulator, seed 0
  solved              driving score 100 on Bench2Drive, HD-Score of 0.9 (90 points) or more in HUGSIM
  DrivoR alone        mean of its runs, test by test (data/systems.json names them)
  difference          system minus DrivoR alone, on the same tests
  controls            DrivoR with a simple rule and no agent: not ranked, and left out of the count of unsolved tests
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIMS = ("bench2drive", "hugsim")
PASS = {"bench2drive": 100.0, "hugsim": 90.0}
RESAMPLES, SEED = 10_000, 0
FORMAT = 2  # of website.json; the website ignores files with another number
MODES = {"direct-control": "Direct Control", "reward-scoring": "Reward Scoring", "system-orchestration": "System Orchestration"}


def load(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))


def test_list():
    tests = {s: [] for s in SIMS}
    with open(ROOT / "results" / "tests.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tests[row["simulator"]].append(row["test"])
    return tests


def scores(name, tests):
    """Scores of one run in the order of the test list. A simulator is all there or not there."""
    got = {s: {} for s in SIMS}
    with open(ROOT / "results" / "scores" / f"{name}.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = float(row["score"])
            if not 0 <= value <= 100:
                sys.exit(f"{name}: score {value} of test {row['test']} is not between 0 and 100")
            if row["test"] in got[row["simulator"]]:
                sys.exit(f"{name}: test {row['test']} is listed twice")
            got[row["simulator"]][row["test"]] = value
    out = {}
    for s in SIMS:
        if not got[s]:
            continue
        missing, extra = set(tests[s]) - set(got[s]), set(got[s]) - set(tests[s])
        if missing or extra:
            sys.exit(f"{name}: {len(missing)} tests of {s} are missing, {len(extra)} are not in the test list")
        out[s] = np.array([got[s][t] for t in tests[s]])
    return out


def interval(parts):
    """95% interval of the mean of the given simulators, each resampled on its own."""
    rng = np.random.default_rng(SEED)
    means = [x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(1) for x in parts]
    return np.percentile(sum(means) / len(means), [2.5, 97.5])


def marks(run, reference=None, solved=None):
    """Mark, interval, solved tests and difference for each simulator and for both together."""
    out = {}
    for key in (*SIMS, "overall"):
        use = SIMS if key == "overall" else (key,)
        if any(s not in run for s in use):
            continue
        parts = [run[s] for s in use]
        lo, hi = interval(parts)
        entry = {"mark": np.mean([x.mean() for x in parts]), "lo": lo, "hi": hi,
                 "solved": sum((solved or solved_tests(run))[s] for s in use)}
        if reference is not None:
            entry["diff"] = entry["mark"] - np.mean([reference[s].mean() for s in use])
        out[key] = {k: round(float(v), 4) for k, v in entry.items()}
    return out


def solved_tests(run):
    return {s: int((x >= PASS[s] - 1e-6).sum()) for s, x in run.items()}


def leaderboard():
    meta, tests = load("systems"), test_list()
    chosen = meta["baseline"]["runs"]
    runs = {name: scores(name, tests) for s in SIMS for name in chosen[s]}
    mean = {s: np.mean([runs[n][s] for n in chosen[s]], axis=0) for s in SIMS}
    solved = {s: float(np.mean([solved_tests(runs[n])[s] for n in chosen[s]])) for s in SIMS}
    base = {k: v for k, v in meta["baseline"].items() if k != "runs"} | {"marks": marks(mean, solved=solved)}
    systems, all_runs = [], list(runs.values())
    for item in meta["systems"]:
        run = scores(item["scores"], tests)
        all_runs.append(run)
        systems.append({k: v for k, v in item.items() if k != "scores"} | {"marks": marks(run, mean)})
    systems.sort(key=lambda x: -x["marks"].get("overall", x["marks"].get("bench2drive"))["mark"])
    control_runs = [scores(item["scores"], tests) for item in meta["controls"]]
    controls = [{k: v for k, v in item.items() if k != "scores"} | {"marks": marks(run, mean)} for item, run in zip(meta["controls"], control_runs)]
    never = sum(int((np.max([r[s] for r in all_runs if s in r], axis=0) < PASS[s] - 1e-6).sum()) for s in SIMS)
    return {"round": meta["round"], "updated": meta["updated"], "tests": sum(map(len, tests.values())),
            "runs": sum(len(x) for r in all_runs + control_runs for x in r.values()), "never_solved": never,
            "baseline": base, "controls": controls, "systems": systems, "coming": meta["coming"]}


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def readme_leaderboard(board):
    rows = [(x["marks"]["overall"]["mark"], x) for x in board["systems"] if not x.get("variant")]
    rows += [(x["marks"]["overall"]["mark"], x) for x in [board["baseline"], *board["controls"]] if not x.get("variant")]
    rows.sort(key=lambda r: -r[0])
    out = ["| | Mode | Model | Overall mark [95% interval] | vs DrivoR | Bench2Drive | HUGSIM | Tests solved |",
           "|---:|---|---|---:|---:|---:|---:|---:|"]
    rank = 0
    for _, x in rows:
        m, alone, ranked = x["marks"], x is board["baseline"], "model" in x
        rank += ranked
        o = m["overall"]
        cells = [str(rank) if ranked else "", MODES[x["mode"]] if ranked else "Baseline" if alone else "Control",
                 x["model"] if ranked else f'**{x["name"]}**',
                 f'{o["mark"]:.1f} [{o["lo"]:.1f}, {o["hi"]:.1f}]', "" if alone else signed(o["diff"]),
                 f'{m["bench2drive"]["mark"]:.1f}', f'{m["hugsim"]["mark"]:.1f}', f'{o["solved"]:.0f}']
        out.append("| " + " | ".join(cells) + " |")
    for x in board["coming"]:
        out.append(f'| | {MODES[x["mode"]]} | {x["model"]} | *in progress* | | | | |')
    return "\n".join(out)


def readme_todo(roadmap):
    out = []
    for part in roadmap:
        out.append(f'**{part["title"]}**\n')
        for x in part["items"]:
            text = f'[{x["text"]}]({x["link"]})' if x.get("link") else x["text"]
            out.append(f'- [{"x" if x["status"] == "done" else " "}] {text}')
        out.append("")
    return "\n".join(out).rstrip()


def fill(text, name, body):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        sys.exit(f"README.md: the markers of {name} are missing or not unique")
    return text[:text.index(start) + len(start)] + "\n" + body + "\n" + text[text.index(end):]


def main():
    board = leaderboard()
    site = {"format": FORMAT, "written_by": "scripts/build.py, edit data/ and results/ instead", "project": load("project"),
            "leaderboard": board, "roadmap": load("roadmap"), "news": load("news")}
    files = {ROOT / "website.json": json.dumps(site, ensure_ascii=False, indent=1) + "\n"}
    readme = ROOT / "README.md"
    files[readme] = fill(fill(readme.read_text(encoding="utf-8"), "leaderboard", readme_leaderboard(board)),
                         "todo", readme_todo(site["roadmap"]))
    stale = [p.relative_to(ROOT) for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if "--check" in sys.argv:
        if stale:
            sys.exit("out of date, run python3 scripts/build.py: " + ", ".join(map(str, stale)))
    else:
        for p, text in files.items():
            p.write_text(text, encoding="utf-8")
    for x in [board["baseline"], *board["controls"], *board["systems"]]:
        m = x["marks"].get("overall")
        print(f'{x["mode"]:<20} {x.get("model", x.get("name")):<20} {x.get("setting", x.get("note")):<40}',
              f'{m["mark"]:5.1f} [{m["lo"]:.1f}, {m["hi"]:.1f}]' if m else "Bench2Drive only")
    print(f'{board["tests"]} tests, {board["runs"]} runs, {board["never_solved"]} tests never solved;',
          "written" if stale and "--check" not in sys.argv else "nothing changed")


if __name__ == "__main__":
    main()
