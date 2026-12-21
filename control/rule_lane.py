#!/usr/bin/env python3
"""A worker process of this control experiment: claims tests one at a time and runs each through run_rule.py.

Claims, GPU waiting and the start and stop of CARLA are those of scripts/lanes/lane.py (the workers of the earlier
rounds); state and outputs live in this experiment's own folder. Start through workers.sh."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "lanes"), str(HERE)]
import lane as base  # noqa: E402
import run_rule  # noqa: E402


class Worker(base.Lane):
    def next_job(self):
        everything = self.routes
        self.routes = [(bench, row) for bench, row in everything if run_rule.ready(row)]
        waiting = len(self.routes) < len(everything)
        try:
            return super().next_job() or ("wait" if waiting else None)
        finally:
            self.routes = everything

    def execute(self, bench, row, attempt, path):
        route, args = row["id"], self.args
        tag = f"{bench} {args.provider} {route} (attempt {attempt})"
        log_path = self.state_dir / "logs" / f"{bench}-{args.provider}-{route}-a{attempt}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        cmd = [str(base.PYTHON[bench]), "-u", str(HERE / "run_rule.py"), bench, args.version, "--set", args.set,
               "--params", str(args.params), "--route", route, "--output", str(args.output / bench / args.provider)]
        env = os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(args.gpu)}
        if bench == "b2d":
            cmd += ["--quality", row["renderer_quality"], "--port", str(self.port), "--tm-port", str(self.port + 6)]
            env["PYTHONPATH"] = str(base.MEMORYDRIVOR_ROOT / "bench2drive/nuplan-devkit")
        started, rc, problem = time.time(), None, None
        with open(log_path, "w") as log:
            try:
                with self.gpu_slot(bench):
                    if self.stopping:
                        problem = "worker stopped"
                    elif bench == "b2d" and not self.start_carla(row["renderer_quality"], log):
                        problem = "CARLA did not start"
                    else:
                        self.log(f"run {tag} on GPU {args.gpu}")
                        log.write(f"== {' '.join(cmd)}\n")
                        log.flush()
                        self.child = subprocess.Popen(cmd, cwd=HERE, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                      stderr=subprocess.STDOUT, start_new_session=True)
                        self.ramp(args.ramp_s if bench == "hugsim" else 60)
                if problem is None:
                    rc = self.child.wait()
            finally:
                if self.child is not None and self.child.poll() is None:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    self.child.wait()
                self.child = None
                self.stop_carla()
        if problem:
            return self.release(bench, route, path, problem)
        minutes = (time.time() - started) / 60
        if self.accepted(bench, route):
            self.finish(path, "ok", rc, minutes)
            return self.log(f"accepted {tag} in {minutes:.1f} min")
        if self.stopping:
            return self.release(bench, route, path, "worker stopped")
        details = [Path(p) for p in base.re.findall(r"See (\S+)\s*$", log_path.read_text(errors="replace"), base.re.M)]
        if bench == "b2d" and details and base.carla_not_ready(details[-1]):
            return self.release(bench, route, path, "CARLA not ready before the first decision")
        self.finish(path, "failed", rc, minutes)
        self.log(f"FAILED {tag}: rc {rc} after {minutes:.1f} min; see {details[-1] if details else log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", type=int, required=True, help="100 and up: CARLA ports 29760 + 10 * number")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--set", choices=("exam", "tuning"), required=True)
    parser.add_argument("--bench", default="hugsim")
    parser.add_argument("--jobs", required=True, help="version:parameter file[:name], comma separated, in this order")
    parser.add_argument("--only", type=Path, help="test ids, one per line, in the order to run them")
    parser.add_argument("--need-gb", type=float, default=14)
    parser.add_argument("--ramp-s", type=float, default=20, help="pause between two HUGSIM starts on one GPU")
    args = parser.parse_args()
    if args.worker < 100 or args.gpu in (2, 3):
        parser.error("worker numbers start at 100; GPUs 2 and 3 are not used")
    args.lane, args.no_retry, args.relay, args.yield_to_port = args.worker, False, False, None
    args.need_b2d_gb = args.need_hugsim_gb = args.need_gb
    root = base.DATA_ROOT / "outputs/follow_rule" / args.set
    args.output, args.state = root / "runs", root / "state"
    args.output.mkdir(parents=True, exist_ok=True)
    _, rows = run_rule.tests(args.bench, args.set)
    if args.only:
        rank = {line.strip(): i for i, line in enumerate(args.only.read_text().splitlines()) if line.strip()}
        rows = sorted((row for row in rows if row["id"] in rank), key=lambda row: rank[row["id"]])
    workers = []
    for job in args.jobs.split(","):
        version, params, *name = job.split(":")
        mine = argparse.Namespace(**vars(args))
        mine.version, mine.params = version, (HERE / "params" / params).resolve(strict=True)
        mine.provider = name[0] if name else f"{version}-{mine.params.stem}"
        workers.append(Worker(mine, [(args.bench, row) for row in rows]))
        workers[-1].name = f"worker{args.worker}"

    def stop(*_):
        for worker in workers:
            worker.on_term()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not workers[0].stopping:  # the first job that has a test to run; later jobs do not wait for downloads
        waiting = False
        for worker in workers:
            job = worker.next_job()
            if isinstance(job, tuple):
                worker.execute(*job)
                break
            waiting |= job == "wait"
        else:
            if not waiting:
                break
            workers[0].nap(30)
    workers[0].log("stopped" if workers[0].stopping else "nothing left to run")


if __name__ == "__main__":
    main()
