def plot_gap_vs_dimension(
    *,
    # ---- synthetic data knobs (fixed across the sweep) ----
    synth_users: int = 40,
    synth_pairs: int = 1500,
    synth_beta: float = 5.0,
    n_clusters: int = 5,
    offline_frac: float = 0.2,
    seed: int = 32,

    # ---- what to sweep ----
    d_start: int = 100,
    d_stop: int = 1_000,
    d_step: int = 100,

    # ---- rounds ----
    nr: int = 10,  # <— NEW: number of independent rounds

    # ---- bookkeeping / output ----
    out_root: str = "outputs",
    out_folder: str = "OFFLINE_DIM_SWEEP",
    out_pickle: str = "offline_dim_results.pkl",
    out_png: str = "gap_vs_dimension.png",
):
    """
    Sweeps embedding dimension d over [d_start, d_stop] with step d_step on a synthetic environment.
    Repeats the entire sweep for `nr` rounds with seeds seed+r, saves all rounds, and plots mean ± std.

    For each d (and in each round):
      - generate synthetic pairwise data with same users/pairs/beta/n_clusters
      - cap to 1000 pairs/user (keeps only users with >1000 pairs)
      - pick a random test user among the kept users
      - build a fixed offline subset with fraction `offline_frac`
      - run *all* baselines once; if baseline key == 'off_crlhf2', pass gamma_hat='auto'
      - compute the performance gap J(θ★) − J(θ̂) on the test user's prompts
    """
    import numpy as np, matplotlib.pyplot as plt, torch, pickle, math
    from pathlib import Path

    # ---------------- imports from your codebase ----------------
    from helpers import load_synthetic_pairwise
    import run_hybrid_crlhf as hybrid_runner
    baselines = getattr(hybrid_runner, "baselines", [])
    if not baselines:
        raise RuntimeError("No baselines found in run_hybrid_crlhf.baselines")

    dv = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dims = list(range(int(d_start), int(d_stop) + 1, int(d_step)))
    MIN_KEEP = 1000

    # storage (round, dim) for each baseline
    all_keys = [b["key"] for b in baselines]
    # dict[key] -> np.array of shape (nr, len(dims)) filled with NaNs initially
    gaps_rounds = {k: np.full((nr, len(dims)), np.nan, dtype=float) for k in all_keys}

    # plotting cosmetics pulled from baseline dict
    blabel = {b["key"]: b.get("label", b["key"]) for b in baselines}
    bmark  = {b["key"]: b.get("marker", "o")     for b in baselines}

    # --------------- small helpers ---------------
    def make_ds_synth(emb, pref, idx):
        # pref==1 ⇒ FIRST item wins, pref==0 ⇒ SECOND wins
        out = []
        for i in idx:
            win = 0 if int(pref[i].item()) == 1 else 1
            z   = (emb[i, win] - emb[i, 1 - win]).to(dv)
            out.append((z, 1))  # label unused by runners
        return out

    def compute_gap(theta_hat, φ_all, theta_star):
        θh = theta_hat.to(dv)
        z_star = φ_all @ theta_star                # (N, 2)
        a_star = z_star.argmax(1)                  # (N,)
        z_hat  = φ_all @ θh                        # (N, 2)
        a_hat  = z_hat.argmax(1)                   # (N,)
        idx = torch.arange(φ_all.size(0), device=dv)
        u_star = (φ_all[idx, a_star] @ theta_star) # scalar per prompt
        u_hat  = (φ_all[idx, a_hat ] @ theta_star) # *evaluate under θ★*
        gap = (u_star - u_hat).mean().item()
        return 0.0 if (-1e-7 < gap < 0) else float(gap)

    out_dir = Path(out_root) / out_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_pickle

    # --------------- rounds ---------------
    for r in range(nr):
        seed_r = int(seed + r)
        print(f"\n================= [round {r+1}/{nr}] seed={seed_r} =================")
        rng0 = np.random.default_rng(seed_r)
        torch.manual_seed(seed_r)

        for di, d in enumerate(dims):
            print(f"\n[dim-sweep] (round {r+1}/{nr}) ({di+1}/{len(dims)}) d={d}")

            # ---- load synthetic (oracle θ★ in meta) ----
            combined, meta = load_synthetic_pairwise(
                dataset_name=None,
                device=dv,
                n_users=synth_users,
                d=d,
                pairs_per_user=synth_pairs,
                beta=synth_beta,
                n_clusters=n_clusters,
                seed=seed_r,
            )

            # ---- keep users with >1000 pairs; cap to exactly 1000 ----
            kept = {}
            kept_cnt = 0
            for u, (emb, pref) in combined.items():
                N = emb.size(0)
                if N > MIN_KEEP:
                    idx_np = rng0.permutation(N)[:MIN_KEEP]
                    idx = torch.as_tensor(idx_np, device=emb.device)
                    kept[u] = (emb.index_select(0, idx), pref.index_select(0, idx))
                    kept_cnt += 1
            if kept_cnt == 0:
                print(f"[prep] No users with >{MIN_KEEP} pairs at d={d}; append NaNs.")
                continue
            combined = kept

            user_ids = [u for u in combined if combined[u][0].size(0) > 0]
            test_wid = rng0.choice(user_ids)
            test_idx = user_ids.index(test_wid)
            emb_test, pref_test = combined[test_wid]
            φ_all = emb_test.to(dv)   # (N_eval, 2, d)

            # ---- θ★ = oracle for synthetic ----
            theta_star = meta["theta_true"][test_wid].to(dv)

            # ---- fixed offline subset for this d & round ----
            perm = {uid: rng0.permutation(combined[uid][0].size(0)) for uid in user_ids}

            def build_sampled_for_frac(frac: float):
                sampled = []
                for uid in user_ids:
                    N = combined[uid][0].size(0)  # 1000
                    n_keep = max(1, int(math.ceil(frac * N)))
                    idx = perm[uid][:n_keep] if n_keep < N else perm[uid]
                    sampled.append(make_ds_synth(*combined[uid], idx))
                return sampled

            sampled = build_sampled_for_frac(offline_frac)

            # filter empties + remap test index
            sampled_f, test_idx_f = [], None
            for i, ds in enumerate(sampled):
                if len(ds) > 0:
                    if i == test_idx: test_idx_f = len(sampled_f)
                    sampled_f.append(ds)
            if test_idx_f is None:
                print(f"[warn] Test user vanished after sampling at d={d}; append NaNs.")
                continue

            # ---- run all baselines once at this d ----
            baseline_map = {b["key"]: b for b in baselines}
            for key in all_keys:
                b = baseline_map[key]
                try:
                    runner = b["runner"]
                    if key == "off_crlhf2":
                        # gamma_hat mandatory
                        try:
                            θ_hat = runner(sampled_f, test_idx_f, dv, gamma_hat="auto", offline_frac=offline_frac)
                        except TypeError:
                            try:
                                θ_hat = runner(sampled_f, test_idx_f, dv, gamma_hat="auto")
                            except TypeError:
                                θ_hat = runner(sampled_f, test_idx_f, dv)
                    else:
                        θ_hat = runner(sampled_f, test_idx_f, dv)

                    g = compute_gap(θ_hat, φ_all, theta_star)
                    gaps_rounds[key][r, di] = g

                    with torch.no_grad():
                        cos = torch.nn.functional.cosine_similarity(theta_star[None], θ_hat[None], dim=1).item()
                        a_star = (φ_all @ theta_star).argmax(1)
                        a_hat  = (φ_all @ θ_hat).argmax(1)
                        agree = (a_star == a_hat).float().mean().item()
                    print(f"[{key:<12}] d={d:<5} cos(θ★,θ̂)={cos:.4f}  agree={agree:.4f}  gap={g:.6g}")

                except Exception as e:
                    print(f"[baseline:{key}] FAILED at d={d}: {e}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --------------- aggregate, persist, plot ---------------
    import numpy as np, matplotlib.pyplot as plt, torch, pickle
    from pathlib import Path

    means = {k: np.nanmean(gaps_rounds[k], axis=0) for k in all_keys}
    stds  = {k: np.nanstd (gaps_rounds[k], axis=0) for k in all_keys}

    payload = {
        "meta": {
            "dims": dims,
            "offline_frac": offline_frac,
            "synth_users": synth_users,
            "synth_pairs": synth_pairs,
            "synth_beta": synth_beta,
            "n_clusters": n_clusters,
            "seed": seed,
            "nr": nr,
        },
        # raw per-round gaps
        **{f"gaps_over_d_rounds_{k}": gaps_rounds[k].tolist() for k in all_keys},
        # aggregated
        **{f"mean_gap_over_d_{k}": means[k].tolist() for k in all_keys},
        **{f"std_gap_over_d_{k}":  stds[k].tolist()  for k in all_keys},
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"[save] wrote {out_path.resolve()}")

    # plot mean ± std band
    plt.figure(figsize=(8, 6))
    for key in all_keys:
        y_mu = means[key]
        y_sd = stds[key]
        # line first to capture its color
        (line,) = plt.plot(dims, y_mu, marker=bmark.get(key, "o"), lw=2, ms=4,
                           label=f"{blabel.get(key, key)}")
        c = line.get_color()
        y_lo = y_mu - y_sd
        y_hi = y_mu + y_sd
        plt.fill_between(dims, y_lo, y_hi, alpha=0.18, linewidth=0, color=c)

    plt.xlabel("Dimension (d))")
    plt.ylabel("Suboptimality Gap")
    # plt.title(f"Gap vs. dimension (mean ± std over nr={nr}) | offline frac={offline_frac:.2f} | "
            #   f"users={synth_users}, pairs={synth_pairs}")
    plt.grid(True, which="both", ls="--", lw=.75)
    plt.grid(True, which="both", ls="--", lw=.25)
    plt.minorticks_on(); plt.tight_layout()
    plt.legend(ncol=2, fontsize=9)
    plot_path = Path(out_root) / out_png
    plt.savefig(plot_path, dpi=300)
    print(f"[plot] Figure saved to {plot_path.resolve()}")
    plt.show()

    return {"dims": dims, "means": means, "stds": stds, "rounds": gaps_rounds}


