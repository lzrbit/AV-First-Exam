"""Server side: download the HUGSIM files of the tuning scenes from CDN links that the Mac resolved, check size and
SHA-256, and lay them out as the HUGSIM garage expects. Usage: fetch_dev_assets.py <links.json> <garage> <root> [jobs]"""

import concurrent.futures as cf
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

links, garage, root, jobs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).resolve(), int((sys.argv + ["5"])[4])
spec = importlib.util.spec_from_file_location("prepare_benchmark", garage / "prepare_benchmark.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def target(path):
    if path.startswith("scenes/"):
        _, dataset, name = path.split("/")
        return prepare.scene_dir(root, dataset) / name[:-4]
    _, car, name = path.split("/")
    return prepare.realcar_dir(root) / car / name


def fresh(path):
    """The link file is replaced by newly resolved links from time to time: the CDN links expire after an hour."""
    return next(row["url"] for row in json.loads(links.read_text()) if row["path"] == path)


def fetch(row):
    goal, scene = target(row["path"]), row["path"].startswith("scenes/")
    if (goal / "scene.pth").is_file() if scene else goal.is_file() and goal.stat().st_size == row["size"]:
        return f"have {row['path']}"
    part = root / "downloads" / (row["path"].replace("/", "_") + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    goal.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(200):
        if attempt:
            time.sleep(20)
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "5", "--retry-delay", "3",
                        "--speed-limit", "20000", "--speed-time", "60", "--continue-at", "-", "--output", str(part),
                        fresh(row["path"])])
        if part.is_file() and part.stat().st_size >= row["size"]:
            break
    digest = sha256()
    with part.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if part.stat().st_size != row["size"] or digest.hexdigest() != row["sha256"]:
        part.unlink()
        raise ValueError(f"{row['path']} does not match the size and SHA-256 that Hugging Face lists")
    if scene:
        prepare.extract_scene(part, goal)
        prepare.localize_scene_cfg(goal)
        part.unlink()
    else:
        part.replace(goal)
    return f"ok {row['path']} {row['size'] / 1e6:.0f} MB"


rows = json.loads(links.read_text())  # in the order in which the files are needed
failed = 0
with cf.ThreadPoolExecutor(jobs) as pool:
    futures = {pool.submit(fetch, row): row for row in rows}
    for n, future in enumerate(cf.as_completed(futures), 1):
        try:
            print(f"[{n}/{len(rows)}] {future.result()}", flush=True)
        except Exception as error:
            failed += 1
            print(f"[{n}/{len(rows)}] FAILED {futures[future]['path']}: {error}", flush=True)
print("finished," if not failed else f"{failed} failed,", "root", root, flush=True)
