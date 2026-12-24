"""Read Figure 3 seed files and reconstruct plotted means and 95% intervals."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import sem, t

ROOT = Path(__file__).resolve().parents[1]

def interval(xs):
    a = np.asarray(xs)
    return [float(a.mean()), float(t.ppf(.975, len(a)-1)*sem(a))]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--archive", action="store_true", help="read original campaign layout")
    args = p.parse_args()
    sweep, spectra, active, counts = {}, {}, {}, {}
    trajectories = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for group in ["offline", "reddit", "active"]:
        manifest = json.loads((ROOT/"configs"/f"{group}.json").read_text())
        for task in manifest["tasks"]:
            name, cfg = task["name"], task["config"]
            if group == "offline" and not (cfg["d"]==128 and cfg["weak"]==4 and cfg["coverage"]=="complementary"):
                continue
            gaps = defaultdict(list)
            eig = defaultdict(list)
            for seed in task["seeds"]:
                path = args.work/"figure3"/name/f"{seed}.json.gz"
                if args.archive:
                    filename = f"seed_{seed:05d}.json.gz" if group=="active" else f"seed_{seed:03d}.json"
                    path = args.work/"campaigns"/manifest["campaign"]/"results"/name/filename
                opener = gzip.open if path.suffix==".gz" else open
                with opener(path, "rt") as f:
                    data = json.load(f)
                if group=="active":
                    ex = data.get("experiment",data)
                    chosen = next(r["selected"] for r in ex["methods"] if r["method"]=="off_c2pl" and r["protocol"]=="macro")
                    record = counts.setdefault(name, {"lambda":Counter(),"quantile":Counter()})
                    record["lambda"][str(chosen["lam"])]+=1
                    record["quantile"][str(chosen["parameter"])]+=1
                    for row in ex["active"]:
                        if row["acquisition"] in ["gram","random"]:
                            for point in row["curves"]["paper_weighted"]:
                                trajectories[name][row["acquisition"]][point["round"]].append(point["policy_gap"])
                else:
                    methods = data["offline"]["methods"]
                    if group=="offline":
                        for method in ["off_c2pl","off_c2lub_adapted","kmeans","individual"]:
                            gaps[method].append(methods[method]["policy_gap"])
                    if group=="reddit" or cfg["epsilon"]==.01:
                        for stage in ["before","after"]:
                            eig[stage].append(np.mean([u["coverage_"+stage]["raw_eigenvalues"] for u in methods["off_c2pl"]["users"]],axis=0))
            if gaps:
                sweep[str(cfg["epsilon"])]={k:interval(v) for k,v in gaps.items()}
            if eig:
                spectra[name]={k:np.mean(v,axis=0).tolist() for k,v in eig.items()}
    for name, methods in trajectories.items():
        active[name]={}
        for method, rounds in methods.items():
            points=[]
            for n, values in sorted(rounds.items()):
                assert len(values)==100
                mean, error=interval(values)
                points.append([n,mean,mean-error,mean+error])
            active[name][method]=points
    output=args.output_dir or args.work/"figure3"
    output.mkdir(exist_ok=True, parents=True)
    for file, obj in [("values",dict(sweep=sweep,spectra=spectra,active=active)),("parameter-counts",counts)]:
        (output/f"{file}.json").write_text(json.dumps(obj,indent=2))

if __name__=="__main__":
    main()
