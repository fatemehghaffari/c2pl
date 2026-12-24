from __future__ import annotations
import argparse, math, pickle
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

# ---- baselines + your reddit loader helper live here ----
import run_hybrid_crlhf as hybrid_runner
baselines = getattr(hybrid_runner, "baselines", [])
if not baselines:
    raise RuntimeError("No baselines found in run_hybrid_crlhf.baselines")

def plot_gap_vs_dimension_reddit(
    *,
    pkl_path: str,                   # <- your reddit pairs pickle
    splits: tuple[str, ...] = ("train", "eval"),
    device: str | torch.device = "cuda",

    # sweep
    d_start: int = 50,
    d_stop: int = 768,               # will clamp to embedding dim
    d_step: int = 50,

    # rounds / seeding
    nr: int = 20,
    seed: int = 5,

    # data filter
    offline_frac: float = 0.5,
    min_keep_per_user: int = 1000,   # keep users with > this, cap to exactly this

    # PCA basis settings
    pca_center: bool = True,         # center Z before SVD

    # output
    out_root: str = "outputs",
    out_folder: str = "REDDIT_DIM_SWEEP",
    out_pickle: str = "reddit_dim_results.pkl",
    out_png: str = "reddit_gap_vs_dimension.png",
):
    """
    Reddit d-sweep using your build_combined_from_pickle:
      1) Load combined from pickle (emb: (N,2,768), pref: (N,))
      2) Keep users with > min_keep_per_user pairs; cap to exactly that
      3) Build ONE PCA basis (top max(dims)) on z = x0 - x1 across all kept pairs
      4) For each d, slice the first-d columns of the basis and run baselines
      5) Repeat nr rounds (seed+r): new test user + permutations, same basis
      6) Save per-round gaps, mean/std, and a plot (mean ± std band)
    """
    assert 0.0 < offline_frac <= 1.0
    dv = torch.device(device if torch.cuda.is_available() else "cpu")

    # ---------------- load reddit via YOUR helper ----------------
    # Returns: combined: { wid: (emb (N,2,D), pref (N,)) }, worker_ids: list
    combined, worker_ids = hybrid_runner.build_combined_from_pickle(
        pkl_path,
        splits=splits,
        device=dv,
        # second_renorm=True  # keep your helper’s default if needed
    )
    if not combined:
        raise ValueError("No data loaded from pickle; check pkl_path or splits.")
    # determine original embedding dim (should be 768)
    some_wid = next(iter(combined))
    D_full = combined[some_wid][0].size(-1)
    # clamp sweep to available dim
    d_stop = min(int(d_stop), int(D_full))
    dims = sorted(set(range(int(d_start), d_stop + 1, int(d_step))) | {d_stop})
    if not dims:
        raise ValueError(f"No dims to sweep after clamping to ≤ {D_full}.")
    # ---------------- cap to exactly min_keep_per_user ----------------
    rng0 = np.random.default_rng(seed[0])
    kept = {}
    for wid, (emb, pref) in combined.items():
        N = emb.size(0)
        if N > min_keep_per_user:
            idx = torch.as_tensor(rng0.permutation(N)[:min_keep_per_user], device=emb.device)
            kept[wid] = (emb.index_select(0, idx), pref.index_select(0, idx))
    if not kept:
        raise ValueError(f"No users with > {min_keep_per_user} pairs.")
    combined = kept
    user_ids = list(combined)
    # ---------------- PCA basis on z-differences ----------------
    # Build Z by stacking (x0 - x1) for ALL kept users, ALL capped pairs
    Zs = []
    for wid in user_ids:
        emb, _ = combined[wid]                 # (K,2,D_full)
        z = (emb[:, 0] - emb[:, 1]).to(dv)     # (K,D_full)
        Zs.append(z)
    Z = torch.cat(Zs, dim=0)                   # (M,D_full)
    if pca_center:
        Z = Z - Z.mean(0, keepdim=True)
    # economy SVD: Z ≈ U S V^T -> principal directions are columns of V
    max_d = max(dims)
    U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    V = Vh.t()[:, :max_d]                      # (D_full, max_d)
    del U, S, Vh, Z
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    # ---------------- helpers ----------------
    def make_ds_reddit_projected(emb, pref, idx, P_d):
        # project both arms then make z = x0 - x1 in d-dim space
        sub = emb.index_select(0, idx)                  # (m,2,D_full)
        proj = torch.matmul(sub, P_d)                   # (m,2,d)
        z = proj[:, 0] - proj[:, 1]                     # (m,d)
        y = (pref.index_select(0, idx) == 1).long()     # 1 if first wins
        return [(z[i], int(y[i].item())) for i in range(z.size(0))]

    def compute_gap(theta_hat, phi_test, theta_star):
        z_star = phi_test @ theta_star
        a_star = z_star.argmax(1)
        z_hat  = phi_test @ theta_hat
        a_hat  = z_hat.argmax(1)
        idx = torch.arange(phi_test.size(0), device=dv)
        u_star = (phi_test[idx, a_star] @ theta_star)
        u_hat  = (phi_test[idx, a_hat ] @ theta_star)
        g = (u_star - u_hat).mean().item()
        return 0.0 if (-1e-7 < g < 0) else float(g)

    # storage: per-baseline (nr x |dims|)
    all_keys = [b["key"] for b in baselines]
    gaps_rounds = {k: np.full((nr, len(dims)), np.nan, dtype=float) for k in all_keys}

    # ---------------- rounds ----------------
    for r in range(nr):
        seed_r = int(seed[r])
        print(f"\n================= [round {r+1}/{nr}] seed={seed_r} =================")
        rng = np.random.default_rng(seed_r)
        torch.manual_seed(seed_r)

        # choose test worker among kept
        test_wid = rng.choice(user_ids)
        emb_test_full, pref_test_full = combined[test_wid]   # (K,2,D_full)

        # fixed offline subset per round (same count for all users)
        perm = {uid: rng.permutation(min_keep_per_user) for uid in user_ids}
        n_keep = max(1, int(math.ceil(offline_frac * min_keep_per_user)))

        for di, d in enumerate(dims):
            P_d = V[:, :d]     # (D_full, d)

            # build sampled datasets for all users at this d
            sampled = []
            test_idx_f = None
            for i, uid in enumerate(user_ids):
                emb, pref = combined[uid]
                idx = torch.as_tensor(perm[uid][:n_keep], device=emb.device)
                ds = make_ds_reddit_projected(emb, pref, idx, P_d)
                if len(ds) > 0:
                    if uid == test_wid: test_idx_f = len(sampled)
                    sampled.append(ds)
            if test_idx_f is None:
                print(f"[warn] test user vanished at d={d}; skip")
                continue

            # project test user's features for evaluation
            phi_test = torch.matmul(emb_test_full.to(dv), P_d)    # (K,2,d)

            # θ★ on ALL available pairs for test user in d-space (ridge on z)
            z_all = (phi_test[:, 0] - phi_test[:, 1])             # (K,d)
            I = torch.eye(d, device=dv)
            lam = 1.0
            theta_star = torch.linalg.solve(lam * I + z_all.t() @ z_all, z_all.sum(0))

            # run baselines
            bmap = {b["key"]: b for b in baselines}
            for key in all_keys:
                b = bmap[key]
                try:
                    if key == "off_crlhf2":
                        try:
                            theta_hat = b["runner"](sampled, test_idx_f, dv, gamma_hat="auto", offline_frac=offline_frac)
                        except TypeError:
                            try:
                                theta_hat = b["runner"](sampled, test_idx_f, dv, gamma_hat="auto")
                            except TypeError:
                                theta_hat = b["runner"](sampled, test_idx_f, dv)
                    else:
                        theta_hat = b["runner"](sampled, test_idx_f, dv)

                    g = compute_gap(theta_hat.to(dv), phi_test.to(dv), theta_star.to(dv))
                    gaps_rounds[key][r, di] = g

                    with torch.no_grad():
                        cos = torch.nn.functional.cosine_similarity(theta_star[None], theta_hat[None].to(dv), dim=1).item()
                        a_star = (phi_test @ theta_star).argmax(1)
                        a_hat  = (phi_test @ theta_hat).argmax(1)
                        agree = (a_star == a_hat).float().mean().item()
                    print(f"[{key:<12}] d={d:<4}  cos={cos:.4f}  agree={agree:.4f}  gap={g:.6g}")

                except Exception as e:
                    print(f"[baseline:{key}] FAILED at d={d}: {e}")

            if torch.cuda.is_available(): torch.cuda.empty_cache()

    # ---------------- aggregate & save ----------------
    means = {k: np.nanmean(gaps_rounds[k], axis=0) for k in all_keys}
    stds  = {k: np.nanstd (gaps_rounds[k], axis=0) for k in all_keys}

    out_dir = Path(out_root) / out_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / out_pickle
    payload = {
        "meta": {
            "dims": dims,
            "offline_frac": offline_frac,
            "seed": seed,
            "nr": nr,
            "data_mode": "reddit",
            "min_keep_per_user": min_keep_per_user,
            "projection": "pca(z-diff)",
            "pkl_path": str(pkl_path),
        },
        **{f"gaps_over_d_rounds_{k}": gaps_rounds[k].tolist() for k in all_keys},
        **{f"mean_gap_over_d_{k}": means[k].tolist() for k in all_keys},
        **{f"std_gap_over_d_{k}":  stds[k].tolist()  for k in all_keys},
    }
    with out_pkl.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[save] wrote {out_pkl.resolve()}")

    # ---------------- quick plot ----------------
    plt.figure(figsize=(9, 4.8))
    for key in all_keys:
        (line,) = plt.plot(dims, means[key], lw=2, label=key)
        c = line.get_color()
        y = np.array(means[key]); s = np.array(stds[key])
        plt.fill_between(dims, y - s, y + s, color=c, alpha=0.18, linewidth=0)
    plt.xlabel("Embedding dimension d (≤ original)")
    plt.ylabel("Gap  J(θ★) − J(θ̂)")
    plt.grid(True, which="both", ls="--", lw=.4); plt.minorticks_on(); plt.tight_layout()
    plt.legend(ncol=2, fontsize=9)
    out_png_path = out_dir / out_png
    plt.savefig(out_png_path, dpi=300)
    print(f"[plot] Figure saved to {out_png_path.resolve()}")
    plt.show()

    return {"dims": dims, "means": means, "stds": stds}

