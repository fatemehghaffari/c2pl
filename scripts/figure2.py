"""Run one of the original paper experiments."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c2pl/original"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=int, choices=range(1, 5))
    parser.add_argument("dataset", choices=["synthetic", "reddit"])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    import run_hybrid_crlhf as runner
    from d_sweep import plot_gap_vs_dimension
    from d_sweep_reddit import plot_gap_vs_dimension_reddit
    from gamma_sweep import plot_gap_vs_gamma_auto
    if not torch.cuda.is_available():
        parser.error("The original implementation requires a CUDA GPU.")
    output = Path(os.environ["C2PL_WORK"]) / "figure2" / f"exp{args.experiment}-{args.dataset}"
    output.mkdir(parents=True, exist_ok=True)
    reddit = args.dataset == "reddit"
    data = Path(os.environ.get("C2PL_DATA", "data")) / "worker_pairs_roberta_full.pkl"
    if reddit and not data.is_file():
        parser.error(f"Prepare the Reddit embeddings first: {data}")
    common = dict(nr=args.runs, out_root=str(output), out_folder=".")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.experiment == 1:
        loader = lambda _, device: runner.build_combined_from_pickle(str(data), device=device)
        runner.plot_gap_vs_fraction_auto(**common, data_mode=args.dataset, dataset_loader=loader,
            baselines=runner.baselines, synth_d=768, synth_beta=5, seed=args.seed)
    elif args.experiment == 2:
        curves = []
        for i in range(args.runs):
            seed = args.seed + i
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            curves.append(runner.wrapper(pkl_path=str(data), data_mode=args.dataset, tau=500,
                offline_frac=.2, synth_d=768, synth_beta=10, synth_seed=seed, n_clusters=8,
                synth_noise=True, synth_noise_scale=.03, synth_sample_size_list=[20000] + [2000]*39))
        runs = np.asarray(curves)
        names = ["ADA-Off-C2PL", "Random", "APO"]
        np.savez(output / "gaps.npz", **dict(zip(names, runs.transpose(1, 0, 2))))
        for name, series in zip(names, runs.transpose(1, 0, 2)):
            plt.plot(np.arange(4, 4+series.shape[1]), series.mean(axis=0), label=name)
        plt.xlabel("Last round in five-point moving average")
        plt.ylabel("Policy gap")
        plt.legend()
        plt.savefig(output / "hybrid.png")
    elif args.experiment == 3:
        if reddit:
            plot_gap_vs_dimension_reddit(**common, pkl_path=str(data), d_start=100, d_stop=768,
                d_step=100, seed=list(range(args.seed, args.seed+args.runs)), offline_frac=.2)
        else:
            plot_gap_vs_dimension(**common, d_start=100, d_stop=800, d_step=100, n_clusters=4,
                offline_frac=.7, seed=args.seed)
    else:
        grid = json.loads((ROOT / "configs" / f"threshold-{args.dataset}.json").read_text())
        combined = runner.build_combined_from_pickle(str(data), device="cuda")[0] if reddit else None
        plot_gap_vs_gamma_auto(**common, combined=combined, data_mode=args.dataset, **grid)

if __name__ == "__main__":
    main()
