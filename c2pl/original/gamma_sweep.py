import numpy as np, matplotlib.pyplot as plt, torch, pickle, math
from pathlib import Path
from copy import deepcopy
from helpers import load_synthetic_pairwise

def _theta_star_peruser_mle(
    combined, 
    test_index, 
    lam: float = 1.0, 
    device: str | torch.device = "cuda",
    mode: str = "peruser",    # "peruser" or "global"
    ):
    """
    θ★ by logistic MLE with ℓ2 regularization.

    mode:
      - "peruser": use ONLY the test user's pairs (original behavior)
      - "global":  use ALL users' pairs (pooled across users)
    """
    if mode not in ("peruser", "global"):
        raise ValueError("mode must be 'peruser' or 'global'")

    # which users to include
    if mode == "peruser":
        user_ids = [list(combined)[test_index]]
    else:
        user_ids = list(combined)

    Z_list, Y_list = [], []
    for uid in user_ids:
        emb, pref = combined[uid]
        emb, pref = emb.to(device), pref.to(device)
        N = emb.size(0)
        if N == 0:
            continue
        idx = torch.arange(N, device=device)
        # fixed orientation and labels: z = φ0 − φ1 ; y = 1 iff first is preferred
        z = emb[idx, 0] - emb[idx, 1]
        Z_list.append(z)
        Y_list.append((pref == 1).float().to(device))

    if not Z_list:
        raise ValueError("No pairs available for the requested mode")

    Z = torch.cat(Z_list, dim=0)   # (T, d)
    y = torch.cat(Y_list, dim=0)   # (T,)

    d = Z.size(1)
    theta = torch.zeros(d, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Z @ theta
        # logistic loss with ℓ2 regularization (same as off_crlhf.mle)
        loss_pos = torch.nn.functional.softplus(-logits) * y
        loss_neg = torch.nn.functional.softplus( logits) * (1 - y)
        obj = (loss_pos + loss_neg).sum() + 0.05 * lam * (theta @ theta)
        obj.backward()
        return obj

    opt.step(closure)
    return theta.detach()


def plot_gap_vs_gamma_auto(
    *,
    # ---- dataset inputs ----
    combined: dict | None = None,
    dataset_name: str | None = None,    # ignored for reddit; kept for API compatibility
    data_mode: str = "reddit",          # "reddit" or "synthetic"
    synth_users: int = 40,
    synth_d: int = 256,
    synth_pairs: int = 1500,
    synth_beta: float = 1.0,

    # ---- baselines ----
    crlhf2_key: str = "off_crlhf2",     # the ONLY baseline that changes with gamma_hat
    star_key: str = "mle",              # how to compute θ★ on ALL data

    # θ★ options (kept consistent with your other function)
    svd_rank: int | None = 16,
    svd_center: bool = True,
    svd_lam: float = 1.0,

    # ---- experiment knobs ----
    gamma_vals: list[float] | None = None,  # values of \hat{γ} to sweep
    offline_frac: float = 0.2,              # fixed fraction of each user's (capped) data
    seed: int = 1,
    nr: int = 1,                           # number of independent rounds

    # ---- output ----
    out_root: str = "outputs",
    out_folder: str = "OFFLINE_GAMMA_SWEEP",
    out_pickle: str = "offline_gamma_results.pkl",
    out_png: str = "gap_vs_gamma.png",
    ):
    """
    Repeats the γ̂-sweep nr times with different RNG seeds (seed + r):
      - re-picks test user each round among filtered users (1000 pairs kept)
      - re-subsamples the offline_frac per user each round
      - re-fits everything per round
    Plots mean gap over rounds with a ±1 std shaded band, and saves all per-round
    curves in the pickle:
        payload["gaps_over_gamma_<key>"] -> shape (nr, len(gamma_vals))
        payload["per_round_test_wid"]    -> list[str] length nr
        payload["per_round_seed"]        -> list[int] length nr
    """


    # ---------------- sanity & defaults ----------------
    assert 0.0 < offline_frac <= 1.0, "`offline_frac` must be in (0,1]."
    if gamma_vals is None:
        gamma_vals = [0.1, 0.5, 1, 5, 10, 50, 100]
    G = len(gamma_vals)

    import run_hybrid_crlhf as hybrid_runner
    baselines = getattr(hybrid_runner, "baselines", [])
    baseline_map_template = {b["key"]: b for b in (baselines or [])}

    from run_hybrid_crlhf import runner_off_crlhf2  # noqa: F401

    torch.manual_seed(seed)
    dv = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if data_mode == "synthetic":
        star_key = "oracle"

    # ---------------- load / normalize -----------------
    if combined is None:
        if data_mode == "reddit":
            # Fixed path load (no input arg)
            pkl_path = "data/worker_pairs_roberta_full.pkl"
            combined, _worker_ids = hybrid_runner.build_combined_from_pickle(
                pkl_path,
                device=dv,
                second_renorm=True,   # keep aligned with your typical scaling
            )
            meta = {}
        elif data_mode == "synthetic":
            combined, meta = load_synthetic_pairwise(
                dataset_name,
                device=dv,
                n_users=synth_users,
                d=synth_d,
                pairs_per_user=synth_pairs,
                beta=synth_beta,
                n_clusters=4,
                seed=seed,
            )
        else:
            raise ValueError("data_mode must be 'reddit' or 'synthetic'")
    else:
        meta = {}

    combined_full = deepcopy(combined)

    # === filter: keep only users with >1000 pairs, we'll cap to exactly 1000 per round ===
    MIN_KEEP = 1000
    filtered = {}
    kept_count = 0
    for u, (emb, pref) in combined.items():
        N = emb.size(0)
        if N > MIN_KEEP:
            filtered[u] = (emb, pref)
            kept_count += 1
    combined = filtered
    if kept_count == 0:
        raise ValueError("No users have more than 1000 pairs; nothing to run on.")
    print(f"[prep] kept users with >{MIN_KEEP} pairs: {kept_count} (each will be capped to {MIN_KEEP} per round)")

    user_ids_all = [u for u in combined if combined[u][0].size(0) > 0]
    if not user_ids_all:
        raise ValueError("No users with data after filtering/capping.")

    # per-user normalization hook (identity here; data already normalized upstream)
    for u in user_ids_all:
        emb, pref = combined[u]
        combined[u] = (emb, pref)

    # ---------------- adapters -------------------------
    if data_mode == "synthetic":
        # pref==1 ⇒ FIRST item wins. Runners expect z = (winner − loser)
        def make_ds(emb, pref, idx):
            out = []
            for i in idx:
                win = 0 if int(pref[i].item()) == 1 else 1
                z   = (emb[i, win] - emb[i, 1 - win]).to(dv)
                out.append((z, 1))
            return out
    else:
        # Reddit: same semantics as your build_combined_from_pickle
        def make_ds(emb, pref, idx):
            # label 1 iff FIRST is preferred; z = (first − second)
            return [((emb[i,0] - emb[i,1]).to(dv), int(pref[i].item() == 1)) for i in idx]

    # ---------------- θ★ helpers -----------------------
    def _theta_star_svd_projected(comb, test_uid, rank=svd_rank, center=svd_center, lam=svd_lam):
        user_ids = [u for u in comb.keys()]
        U = len(user_ids); dloc = comb[test_uid][0].size(-1)
        M = torch.zeros((U, dloc), device=dv)
        for ui, uid in enumerate(user_ids):
            emb, pref = comb[uid]
            N = emb.size(0)
            if N == 0: continue
            y = (pref == 1).long().to(dv)
            idx = torch.arange(N, device=dv)
            z = emb.to(dv)[idx, y] - emb.to(dv)[idx, 1 - y]
            M[ui] = z.mean(0)
        if center: M = M - M.mean(0, keepdim=True)
        U_s, S_s, Vh = torch.linalg.svd(M, full_matrices=False)
        if rank is not None:
            r = min(rank, U_s.size(1))
            Vh = Vh[:r, :]
        V = Vh.t()
        emb, pref = comb[test_uid]
        y = (pref == 1).long().to(dv); idx = torch.arange(emb.size(0), device=dv)
        z = emb.to(dv)[idx, y] - emb.to(dv)[idx, 1 - y]
        I = torch.eye(dloc, device=dv)
        theta_u = torch.linalg.solve(lam*I + z.t() @ z, z.sum(0))
        theta_p = (theta_u @ V) @ V.t()
        return theta_p

        
    def _build_theta_star(star_key_local, combined_cap, test_uid):
        # 1) SVD projection option
        if star_key_local == "svd":
            return _theta_star_svd_projected(combined_cap, test_uid)

        # 2) Oracle (synthetic only)
        if star_key_local == "oracle":
            if data_mode != "synthetic":
                raise ValueError("`star_key='oracle'` only valid with `data_mode='synthetic'`.")
            return meta["theta_true"][test_uid].to(dv)

        # 3) Logistic MLE options for θ★ (NOT baselines)
        if star_key_local in ("mle", "peruser_mle", "peruser_logit", "global_mle", "global_logit", "pooled_mle"):
            mode = "global" if ("global" in star_key_local or "pooled" in star_key_local) else "peruser"
            user_ids_full = list(combined_full.keys())
            try:
                test_idx_full = user_ids_full.index(test_uid)
            except ValueError:
                # Fallback if test_uid not present for some reason
                test_idx_full = 0
            return _theta_star_peruser_mle(
                combined_full, 
                test_index=test_idx_full, 
                lam=svd_lam, 
                device=dv, 
                mode=mode,
            )

        # 4) Otherwise, try to use a baseline runner as θ★ (rare)
        baseline_map = {b["key"]: b for b in (baselines or [])}
        if star_key_local not in baseline_map:
            raise ValueError(f"`star_key={star_key_local}` not in baselines and not a known θ★ method.")
        user_ids = list(combined_cap.keys())
        datasets_full = [
            make_ds(*combined_cap[u], range(min(MIN_KEEP, combined_cap[u][0].size(0))))
            for u in user_ids
        ]
        test_idx = user_ids.index(test_uid)
        return baseline_map[star_key_local]["runner"](datasets_full, test_idx, dv)



    # ---------------- evaluation helper ----------------
    def _compute_gap(theta_hat, emb_test, theta_star):
        θh = theta_hat.to(dv)
        φ_all = emb_test.to(dv)
        N_eval = φ_all.size(0)
        eval_idx = torch.arange(N_eval, device=dv)
        z_star = φ_all @ theta_star
        a_star = z_star.argmax(1)
        z_hat  = φ_all @ θh
        a_hat  = z_hat.argmax(1)
        u_star = (φ_all[eval_idx, a_star] @ theta_star)
        u_hat  = (φ_all[eval_idx, a_hat ] @ theta_star)
        gap = (u_star - u_hat).mean().item()
        return 0.0 if (-1e-7 < gap < 0) else float(gap)

    # ---------------- storage for ALL rounds -----------
    out_dir = Path(out_root) / out_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_pickle
    print("Saving results to", out_path)

    keys_all = [b["key"] for b in (baselines or [])]
    if crlhf2_key not in keys_all:
        print(f"[warn] crlhf2_key='{crlhf2_key}' not found in baselines; will skip γ̂ sweep.")
    # allocate (nr, G) per key (G=|gamma_vals|)
    gaps_runs: dict[str, np.ndarray] = {
        k: np.full((nr, G), np.nan, dtype=float) for k in keys_all
    }

    per_round_test_wid: list[str] = []
    per_round_seed: list[int] = []

    # ===================================================
    #                     ROUNDS
    # ===================================================
    

    for r in range(nr):
        rseed = seed + r
        rng = np.random.default_rng(rseed)
        torch.manual_seed(rseed)

        # --- cap each user to exactly 1000 with a fresh permutation this round
        combined_cap = {}
        user_ids = list(user_ids_all)
        for uid in user_ids:
            emb, pref = combined[uid]
            N = emb.size(0)
            idx_np = rng.permutation(N)[:MIN_KEEP]
            idx = torch.as_tensor(idx_np, device=emb.device)
            combined_cap[uid] = (emb.index_select(0, idx), pref.index_select(0, idx))

        # pick test user
        test_uid = rng.choice(user_ids)
        per_round_test_wid.append(str(test_uid))
        per_round_seed.append(int(rseed))

        # --- split TRAIN / EVAL for the TEST user only
        emb_test_all, pref_test_all = combined_cap[test_uid]
        N_test = emb_test_all.size(0)  # == MIN_KEEP
        n_train = max(1, int(math.ceil(offline_frac * N_test)))
        perm_test = torch.as_tensor(rng.permutation(N_test), device=emb_test_all.device)
        train_idx_test = perm_test[:n_train]
        eval_idx_test  = perm_test[n_train:]
        if eval_idx_test.numel() == 0:
            # keep at least a small eval hold-out
            k = min(100, N_test)
            eval_idx_test = perm_test[-k:]
            train_idx_test = perm_test[:-k]

        emb_test_eval = emb_test_all.index_select(0, eval_idx_test)

        # --- build TRAIN datasets for ALL users (test user uses its train split)
        sampled = []
        for uid in user_ids:
            emb_u, pref_u = combined_cap[uid]
            if uid == test_uid:
                idx = train_idx_test
            else:
                N_u = emb_u.size(0)
                n_keep = max(1, int(math.ceil(offline_frac * N_u)))
                idx = torch.as_tensor(rng.permutation(N_u)[:n_keep], device=emb_u.device)
            sampled.append(make_ds(emb_u, pref_u, idx))

        # filter empties & remap test index
        sampled_f, test_idx_f = [], None
        for i, ds in enumerate(sampled):
            if len(ds) > 0:
                if user_ids[i] == test_uid:
                    test_idx_f = len(sampled_f)
                sampled_f.append(ds)
        if test_idx_f is None:
            raise RuntimeError("Test user vanished after sampling.")

        # θ★ for this round (per your STAR_KEY setting)
        theta_star = _build_theta_star(star_key, combined_cap, test_uid).to(dv)

        # rebuild baseline map
        baseline_map = {b["key"]: b for b in (baselines or [])}

        # --- run baselines that are constant w.r.t γ̂ (evaluate on HOLD-OUT)
        for b in (baselines or []):
            key = b["key"]
            if key == crlhf2_key:
                continue
            try:
                θ_hat = b["runner"](sampled_f, test_idx_f, dv)
                g = _compute_gap(θ_hat, emb_test_eval, theta_star)  # <-- hold-out eval
                gaps_runs[key][r, :] = g
                with torch.no_grad():
                    cos = torch.nn.functional.cosine_similarity(theta_star[None], θ_hat[None], dim=1).item()
                print(f"[round {r+1}/{nr} const:{key}] frac={offline_frac:.2f} cos={cos:.4f} gap={g:.6g}")
            except Exception as e:
                print(f"[round {r+1}/{nr} baseline:{key}] failed: {e}")

        # --- γ̂ sweep for CRLHF2 (evaluate on HOLD-OUT)
        if crlhf2_key in baseline_map:
            b = baseline_map[crlhf2_key]
            for j, gh in enumerate(gamma_vals):
                try:
                    try:
                        θ_hat = b["runner"](sampled_f, test_idx_f, dv, gamma_hat=gh, offline_frac=offline_frac)
                    except TypeError:
                        try:
                            θ_hat = b["runner"](sampled_f, test_idx_f, dv, gamma_hat=gh)
                        except Exception:
                            θ_hat = b["runner"](sampled_f, test_idx_f, dv)
                    g = _compute_gap(θ_hat, emb_test_eval, theta_star)  # <-- hold-out eval
                    gaps_runs[crlhf2_key][r, j] = g
                    with torch.no_grad():
                        cos = torch.nn.functional.cosine_similarity(theta_star[None], θ_hat[None], dim=1).item()
                    print(f"[round {r+1}/{nr} γ̂-sweep:{crlhf2_key}] γ̂={gh:.4g} frac={offline_frac:.2f} cos={cos:.4f} gap={g:.6g}")
                except Exception as e:
                    print(f"[round {r+1}/{nr} {crlhf2_key}] failed at γ̂={gh}: {e}")
                    gaps_runs[crlhf2_key][r, j] = np.nan



    # ---------------- persist ALL rounds ----------------
    summary = {}
    for k, M in gaps_runs.items():
        mu = np.nanmean(M, axis=0).tolist()
        sd = np.nanstd(M, axis=0).tolist()
        summary[k] = {"mean": mu, "std": sd}

    payload = {
        "meta": {
            "gamma_vals": gamma_vals,
            "offline_frac": offline_frac,
            "star_key": star_key,
            "crlhf2_key": crlhf2_key,
            "data_mode": data_mode,
            "nr": nr,
            "min_keep": MIN_KEEP,
        },
        "per_round_test_wid": per_round_test_wid,
        "per_round_seed": per_round_seed,
        "summary": summary,
        **{f"gaps_over_gamma_{k}": gaps_runs[k] for k in gaps_runs},
    }

    with (out_dir / out_pickle).open("wb") as f:
        pickle.dump(payload, f)
    print(f"[save] wrote { (out_dir / out_pickle).resolve() }")

    # ---------------- plot mean ± std -------------------
    plt.figure(figsize=(8, 4))
    x_vals = gamma_vals
    for key in gaps_runs:
        Y = gaps_runs[key]          # (nr, G)
        mu = np.nanmean(Y, axis=0)
        sd = np.nanstd(Y, axis=0)

        # line
        label = next((b["label"] for b in baselines if b["key"] == key), key)
        marker = next((b.get("marker", "o") for b in baselines if b["key"] == key), "o")
        (line,) = plt.plot(x_vals, mu, marker=marker, lw=2, label=f"mean gap - {label}")
        # shaded std (lighter color)
        c = line.get_color()
        plt.fill_between(x_vals, mu - sd, mu + sd, alpha=0.18, color=c, linewidth=0)

    plt.xlabel(r"$\hat{\gamma}$")
    plt.ylabel(r"Gap  $J(\theta^\star) - J(\hat{\theta})$")
    plt.title(f"Gap vs. γ̂ | fixed offline frac={offline_frac:.2f} | nr={nr}")
    plt.grid(True, which="both", ls="--", lw=.4); plt.minorticks_on(); plt.tight_layout()
    plt.legend()
    plot_path = (out_dir / out_png)
    plt.savefig(plot_path, dpi=300)
    print("Figure saved to", plot_path.resolve())
    plt.show()
