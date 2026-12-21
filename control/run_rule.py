"""Run one test with the car-following rule, under the protocol of our own DrivoR round (h2/run.py ... native).

The command, environment and acceptance check come from h2/run.py; only the script that is started is replaced by the
wrapper that adds the rule. --set exam: the 200 tests of the paper. --set tuning: the HUGSIM scenes that the exam does
not use (tuning_scenarios.json)."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
H2 = Path(os.environ["H2_REPO"]) / "h2"
sys.path[:0] = [str(H2), str(H2 / "standard_100"), str(H2 / "sparse_b2d")]
import run as exam  # noqa: E402

SCRIPTS = {"hugsim": HERE / "hugsim_rule.py", "b2d": HERE / "run_b2d_rule.py"}
TUNING_SET = "follow-rule-tuning-17-scenes"


def tests(benchmark, which):
    if which == "exam":
        manifest = json.loads((exam.DECK / "manifest.json").read_text())
        return manifest["route_set_id"], manifest[benchmark]["routes"]
    root = Path(os.environ["DATA_ROOT"]) / "datasets/hugsim_dev"
    os.environ["HUGSIM_DATA"] = str(root)
    rows = json.loads((HERE / "tuning_scenarios.json").read_text())
    folder = root / "HUGSIM/ss/scenarios/prechallenge345"
    return TUNING_SET, [{**row, "scenario_file": str(folder / row["dataset"] / f"{row['id']}.yaml")} for row in rows]


def ready(row):
    """The tuning scenes are downloaded while the first of them are already in use."""
    if "scenario_file" not in row or not str(row["scenario_file"]).startswith("/"):
        return True
    root = Path(os.environ["DATA_ROOT"]) / "datasets/hugsim_dev/HUGSIM"
    cars = set(re.findall(r"20\d\d(?:_\d\d){5}", Path(row["scenario_file"]).read_text()))
    return ((root / "ss/scenes" / row["dataset"] / row["scene"]).is_dir()
            and all((root / "3DRealCar" / car / "gs.pth").is_file() for car in cars))


def summary(folder):
    rows = [json.loads(line) for line in (folder / "rule_steps.jsonl").read_text().splitlines()]
    limited = [row["t"] for row in rows if "limited" in row]
    return {"steps": len(rows), "steps_with_vehicle_ahead": sum("gap" in row for row in rows),
            "steps_limited": len(limited), "first_limited_s": limited[0] if limited else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("b2d", "hugsim"))
    parser.add_argument("version", choices=("off", "true", "image"))
    parser.add_argument("--set", choices=("exam", "tuning"), required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--output", type=Path, required=True, help="folder of this version: <route>/accepted.json")
    parser.add_argument("--quality", choices=("Low", "Epic"), help="of the running CARLA server, checked")
    parser.add_argument("--port", type=int, default=30760)
    parser.add_argument("--tm-port", type=int, default=30766)
    args = parser.parse_args()
    args.provider, args.model, args.agy_relay, args.api_relay = "native", None, False, False
    if args.benchmark == "b2d" and args.set != "exam":
        parser.error("Bench2Drive has no tuning set: the rule is fixed on HUGSIM scenes")
    args.route_set, routes = tests(args.benchmark, args.set)
    route, = [row for row in routes if row["id"] == args.route]
    if args.benchmark == "b2d" and route["renderer_quality"] != args.quality:
        parser.error(f"Route {args.route} belongs to picture quality {route['renderer_quality']}")
    project, env = exam.environment(args.benchmark, args.route_set)
    params = args.params.resolve()
    env.update(FOLLOW_RULE_VERSION=args.version, FOLLOW_RULE_PARAMS=str(params))
    if args.set == "tuning":
        env["FOLLOW_RULE_LOG"] = "2" if args.version == "off" else "1"
    os.environ["AV_EXAM_ROUTE_SET_ID"] = args.route_set
    os.environ.pop("AV_HUGSIM_CRITIC_BACKEND", None)
    accepted = args.output.resolve() / args.route / "accepted.json"
    if accepted.is_file():
        print(f"{args.route} already accepted")
        return
    accepted.parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=accepted.parent))
    command = exam.command(args, route, "native", attempt, project)
    command[2] = str(SCRIPTS[args.benchmark])
    log = attempt / (f"standard_native_{args.route}.log" if args.benchmark == "b2d" else "evaluator.log")
    try:
        with log.open("w") as stream:
            subprocess.run(command, cwd=project, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
        scores = exam.verify(args.benchmark, attempt, route, "native", args)
        if args.benchmark == "b2d":
            folder = attempt / f"standard_native_{args.route}"
        else:
            folder, = (attempt / route["dataset"] / args.route / "native").glob("drivor_paper/*")
        used = json.loads((folder / "rule.json").read_text())
        if used["version"] != args.version or used["params_file"] != params.name:
            raise ValueError("The run did not use the rule that was asked for")
        scores["rule"] = {"version": args.version, "params_file": params.name, "params_sha256": used["params_sha256"],
                          **summary(folder)}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        raise SystemExit(f"{args.route} invalid: {error}. See {log}")
    temporary = attempt / "accepted.json"
    temporary.write_text(json.dumps({"route_set_id": args.route_set, "route": args.route, "attempt": attempt.name,
                                     **scores}, indent=2) + "\n")
    temporary.replace(accepted)
    print(f"{args.route} accepted: {scores['score']:.4f}", flush=True)


if __name__ == "__main__":
    main()
