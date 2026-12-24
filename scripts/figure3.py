"""Recompute one array task from the manuscript-only manifests."""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["offline", "reddit", "active"])
    p.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--count", action="store_true")
    args = p.parse_args()
    tasks = json.loads((ROOT / "configs" / f"{args.group}.json").read_text())["tasks"]
    if args.count:
        print(len(tasks))
        return
    import torch
    if not torch.cuda.is_available():
        p.error("A CUDA GPU is required.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    torch.backends.cuda.matmul.allow_tf32 = False
    work = Path(os.environ["C2PL_WORK"])
    task = tasks[args.index]
    cfg = task["config"]
    active = args.group == "active"
    sys.path.insert(0, str(ROOT / "c2pl" / ("followup" if active else "revision")))
    if active:
        from study import run_experiment
    else:
        from experiments import make_synthetic, make_reddit, offline_experiment
    dest = work / "figure3" / task["name"]
    dest.mkdir(parents=True, exist_ok=True)
    for seed in task["seeds"]:
        path = dest / f"{seed}.json.gz"
        if path.exists():
            continue
        if active:
            result = run_experiment(cfg, seed, "cuda")
        else:
            data = make_reddit(cfg, seed, work) if args.group=="reddit" else make_synthetic(cfg, seed)
            result = {"offline":offline_experiment(data, seed, cfg.get("lambdas", [.01,.1,1.,10.]))[0]}
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as out:
            json.dump(result,out,allow_nan=False)
        tmp.replace(path)

if __name__ == "__main__":
    main()
