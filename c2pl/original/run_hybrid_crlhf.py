# run_embeddings_hybrid_single.py
from __future__ import annotations
import time, pickle, numpy as np, torch, matplotlib.pyplot as plt
from contextlib import contextmanager
from typing import Dict, List, Sequence, Tuple

from hybrid_crlhf import run_hybrid_gpu, run_random_gpu             # single-run GPU core
from off_crlhf    import run_off_crlhf_gpu , run_off_crlhf2_gpu, _run_kmeans_gpu
from pathlib import Path
from DBSCAN_improve import OffDBSCAN_improve
from baselines import (
    run_off_linucb_neighbor_adapter,
    run_off_linucb_ind_adapter,
    run_off_linucb_pooled_adapter,
    run_off_baseline_adapter,
)
import random
from helpers import load_synthetic_pairwise
# ───────────────── timing helper ───────────────────────────────────────────
@contextmanager
def tic(msg: str):
    t0 = time.perf_counter()
    yield
    print(f"[TIMER] {msg:35s}: {time.perf_counter() - t0:7.3f} s")

# def greedy(theta: torch.Tensor, pair: torch.Tensor) -> int:
#     return int(torch.argmax(pair @ theta).item())
def greedy(θ, pair):
    v0, v1 = θ @ pair[0], θ @ pair[1]
    return 0 if v0 > v1 or (v0 == v1 and torch.rand(()) < 0.5) else 1


def subopt_gap(theta_star: torch.Tensor, theta: torch.Tensor, emb: torch.Tensor) -> float:
    """Average regret (J★ − Jθ) over *all* prompt pairs in *emb*."""
    emb = to_pair_tensor(emb)
    z_star  = emb @ theta_star          # (N,2)
    z_learn = emb @ theta               # (N,2)
    a_star  = torch.argmax(z_star, 1)
    a_learn = torch.argmax(z_learn,1)
    idx = torch.arange(emb.size(0), device=emb.device)
    J_star  = (theta_star @ emb[idx, a_star].transpose(0,1)).mean()
    J_learn = (theta_star @ emb[idx, a_learn].transpose(0,1)).mean()
    return (J_star - J_learn).item()

def to_pair_tensor(emb: torch.Tensor) -> torch.Tensor:
    """Return (N,2,d) float32 tensor with unit‑norm rows."""
    if emb.ndim == 3 and emb.shape[1] == 2:
        out = emb
    elif emb.ndim == 2:
        if emb.shape[0] % 2:
            raise ValueError("flattened tensor must have even #rows")
        out = emb.view(emb.shape[0] // 2, 2, emb.shape[1])
    else:
        raise ValueError(f"unexpected emb shape {tuple(emb.shape)}")
    out = out.float()
    # out = out / (out.norm(dim=-1, keepdim=True) + 1e-12)
    mins  = out.amin(dim=-1, keepdim=True)          # (…,1)
    maxs  = out.amax(dim=-1, keepdim=True)          # (…,1)
    range = (maxs + mins).clamp_min(1e-12)          # avoid /0
    out = (out + mins) / range
    # out = (out / (out.norm(dim=-1, keepdim=True) + 1e-12))   # ensure ‖φ‖₂ ≤ 1
    return out

def pref_labels(pref: torch.Tensor, *, device: str|torch.device = "cpu") -> torch.Tensor:
    """Return a 0/1 tensor **y** of the same length as *pref*.

    *pref* may contain any integer codes – most datasets use
    • `1`  → user prefers the **first** response in the pair (φ₀)
    • `0`  → user prefers φ₁  (or `‑1` in some corpora)

    The helper maps these to the binary {0,1} convention expected by
    Off‑/Hybrid‑CRLHF:  **y = 1** means *first response preferred*.
    Unknown codes raise a ValueError so issues surface early.
    """
    pref = pref.to(torch.device(device if torch.cuda.is_available() else "cpu"))
    if not torch.is_floating_point(pref):
        pref = pref.long()

    # accepted encodings --------------------------------------------------
    if pref.min() >= 0 and pref.max() <= 1:
        return pref.float()            # already 0/1
    if pref.min() >= -1 and pref.max() <= 1:
        # Map -1 → 0  (many datasets use −1 for "second response preferred")
        return (pref == 1).float()

    raise ValueError("Unexpected preference codes; expected {0,1} or {‑1,1}.")

def _build_user_matrix_M(combined, device):
    user_list = list(combined)
    U = len(user_list)
    d = combined[user_list[0]][0].size(-1)
    M = torch.zeros((U, d), device=device, dtype=torch.float32)
    for ui, uid in enumerate(user_list):
        emb, pref = combined[uid]
        emb, pref = emb.to(device), pref.to(device)
        N = emb.size(0)
        if N == 0: continue
        y = (pref == 1).long()
        idx = torch.arange(N, device=device)
        phi_pref  = emb[idx, y]
        phi_other = emb[idx, 1 - y]
        z = phi_pref - phi_other
        M[ui] = z.mean(dim=0)
    return M  # U×d

def _theta_user_full_ridge(combined, test_index, lam=0.1, device="cuda"):
    # build Z (always preferred minus other) and r ∈ {+1} per pair
    uid = list(combined)[test_index]
    emb, pref = combined[uid]
    emb, pref = emb.to(device), pref.to(device)
    N, d = emb.size(0), emb.size(-1)
    if N == 0: 
        raise ValueError("Test user has no pairs")

    y = (pref == 1).long()
    idx = torch.arange(N, device=device)
    z = emb[idx, y] - emb[idx, 1 - y]                     # (N,d)
    # ridge stats
    I = torch.eye(d, device=device, dtype=torch.float32)
    S = lam * I + z.T @ z                                  # (d,d)
    b = z.sum(dim=0)                                       # (d,)  <-- r=+1 per pair by construction
    theta = torch.linalg.solve(S, b)
    return theta / theta.norm().clamp_min(1e-12)


def _theta_star_peruser_mle(
    combined, 
    test_index, 
    lam: float = 1, 
    device: str | torch.device = "cuda",
    mode: str = "peruser",    # "peruser" (default) or "global"
    ):
    """
    θ★ by logistic MLE with ℓ2 regularization.

    mode:
      - "peruser":   use ONLY the test user's pairs (original behavior)
      - "global":    use ALL users' pairs (pooled across users)

    Returns the raw θ (caller can normalize).
    """
    # pick which users to include
    if mode not in ("peruser", "global"):
        raise ValueError("mode must be 'peruser' or 'global'")

    if mode == "peruser":
        user_ids = [list(combined)[test_index]]
    else:  # "global"
        user_ids = list(combined)


    Z_list, Y_list = [], []
    for uid in user_ids:
        emb, pref = combined[uid]
        emb, pref = emb.to(device), pref.to(device)
        N = emb.size(0)
        if N == 0:
            continue
        idx = torch.arange(N, device=device)
        z = emb[idx, 0] - emb[idx, 1]                         # fixed orientation: φ0 - φ1
        Z_list.append(z)
        Y_list.append((pref == 1).float().to(device))         # 1 if first preferred else 0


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
        loss = torch.nn.functional.softplus(-logits) * y \
             + torch.nn.functional.softplus( logits) * (1 - y)
        obj = loss.sum() + 0.05 * lam * (theta @ theta)
        obj.backward()
        return obj

    opt.step(closure)
    theta = theta.detach()
    return theta


# import matplotlib.pyplot as plt
from math import ceil
from random import Random

import math, numpy as np, torch, matplotlib.pyplot as plt
from contextlib import contextmanager
from typing import Sequence, Tuple, List, Dict



def build_combined_from_pickle(
    pkl_path: str,
    *,
    splits: tuple[str, ...] = ("train", "eval"),
    device: str | torch.device = "cpu",
    second_renorm: bool = True,   # keep True to match your current scaling
    ) -> tuple[dict, list]:
    """
    Returns:
      combined: { wid: (emb_all(N,2,d), pref_all(N,)) } with:
        - emb rows L2-normalized (after your to_pair_tensor min-max+L2)
        - pref mapped to {0,1}, where 1 means the FIRST response is preferred
      worker_ids: list(raw.keys()) for stable indexing
    """
    import pickle, torch
    raw = pickle.load(open(pkl_path, "rb"))   # {wid:{train,eval}->{emb,pref}}
    worker_ids = list(raw)

    combined: dict = {}
    for wid in worker_ids:
        emb_parts, pref_parts = [], []

        for split in splits:
            if split not in raw[wid]:
                continue

            # (N,2,d) or (2N,d) → (N,2,d), min-max then L2 (per your helper)
            emb = to_pair_tensor(torch.as_tensor(raw[wid][split]["emb"]))
            # if second_renorm:
            #     emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            # map {-1,1} or {0,1} → {0,1}; 1 means "first response preferred"
            pref = pref_labels(torch.as_tensor(raw[wid][split]["pref"]), device=device).long()

            if emb.numel() == 0:
                continue
            emb_parts.append(emb.to(device))
            pref_parts.append(pref.to(device))

        if emb_parts:   # skip workers with no usable pairs
            emb_all  = torch.cat(emb_parts, 0)        # (N,2,d)
            pref_all = torch.cat(pref_parts, 0)       # (N,)
            combined[wid] = (emb_all, pref_all)

    return combined, worker_ids

import builtins as _bi


def run_off_dbscan_adapter(
    *,
    sampled: list[list[tuple[torch.Tensor, int]]],  # per-user [(z, y)]
    test_user: int,
    eps: float = 0.6,
    min_samples: int = 5,
    lam: float = 1e-3,
    C1: float = 1.0,
    ni: int = 1,
    device: str | torch.device = "cuda",
    dbscan_cls=None,
    ):
    """
    Fast GPU adapter:
      - builds S_u = lam*I + Z_u^T Z_u,  b_u = Z_u^T r_u  (vectorized torch)
      - warm-starts theta_u = solve(S_u, b_u) for all users
      - calls OffDBSCAN_improve.update() (GPU) to cluster + CF
      - returns {"aggregated": {u: {"theta": torch.Tensor(d,)}}}
    """
    import torch, numpy as np
    if dbscan_cls is None:
        raise NameError("OffDBSCAN_improve not provided. Pass dbscan_cls=OffDBSCAN_improve.")

    dv = torch.device(device if isinstance(device, str) else device)
    if dv.type == "cuda" and not torch.cuda.is_available():
        dv = torch.device("cpu")

    nu = len(sampled)
    if nu == 0:
        raise ValueError("sampled is empty")

    # infer d from first non-empty user
    first_u = next(i for i in range(nu) if len(sampled[i]) > 0)
    d = sampled[first_u][0][0].numel()
    T = sum(len(s) for s in sampled)

    # init algo (GPU class)
    algo = dbscan_cls(nu=nu, d=d, T=T, ni=ni, eps=eps, min_samples=min_samples, C1=C1, device=dv)
    algo.ucb_lambda = lam
    I = torch.eye(d, device=dv, dtype=torch.float32)
    S_list: list[torch.Tensor] = []
    B_list: list[torch.Tensor] = []
    N_list: list[int] = []
    theta0 = torch.zeros((nu, d), device=dv, dtype=torch.float32)
    # build per-user stats with torch (GPU) — NO Python loops over pairs
    for u, pairs in enumerate(sampled):
        if not pairs:
            S_u = lam * I.clone()
            b_u = torch.zeros(d, device=dv)
            n_u = 0
        else:
            Z_u = torch.stack([z.to(dv, non_blocking=True) for (z, _) in pairs], dim=0)  # (n_u, d)
            r_u = torch.tensor([1.0 if y == 1 else -1.0 for (_, y) in pairs], device=dv)
            # ridge stats
            S_u = lam * I + Z_u.transpose(0, 1) @ Z_u           # (d,d)
            b_u = Z_u.transpose(0, 1) @ r_u                     # (d,)
            n_u = Z_u.size(0)
        # warm-start θ_u (solve, not inverse)
        theta0[u] = torch.linalg.solve(S_u, b_u)
        S_list.append(S_u)
        B_list.append(b_u)
        N_list.append(n_u)
    # hand stats + warm start to the algo (it accepts torch or numpy)
    algo.S = S_list
    algo.b = B_list
    algo.N = N_list
    algo.theta = theta0  # ensure torch on dv
    import torch.nn.functional as F
    algo.theta = F.normalize(algo.theta, dim=1)
    # one DBSCAN + collaborative filtering pass (GPU)


    import torch.nn.functional as F

    # normalize thetas (you already do this)
    algo.theta = F.normalize(algo.theta, dim=1)

    # --- AUTO-TUNE eps & min_samples from k-NN distances ---
    X = algo.theta            # (nu, d), unit-norm
    nu = X.size(0)

    # Euclidean distance on the unit sphere
    D = torch.cdist(X, X, p=2)                         # (nu, nu)
    # mask self-distances so they don't appear as nearest neighbors
    D = D + torch.eye(nu, device=D.device) * 1e9

    # choose k ≈ 3–5% of users (and at least 3)
    k = max(3, int(0.05 * nu))
    # k-th smallest distance per user (use topk with largest=False)
    kth = D.topk(k, largest=False).values[:, -1]       # (nu,)
    eps_auto = float(kth.median().item() * 1.05)       # small slack
    min_samples_auto = max(3, k)

    # if OffDBSCAN_improve allows updating params post-init:
    algo.eps = eps_auto
    algo.min_samples = min_samples_auto

    # (optional) quick telemetry to see if eps is sensible
    deg = (D <= eps_auto).sum(dim=1) - 1               # neighbor count (excluding self)
    p50 = float(deg.float().median().item())
    p90 = float(torch.quantile(deg.float(), 0.90).item())
    print(f"[DBSCAN] eps={eps_auto:.4f}  min_samples={min_samples_auto}  "
        f"neighbors: p50={p50:.1f} p90={p90:.1f}")

    with torch.no_grad():
        algo.update()

    aggregated = {u: {"theta": algo.theta[u].detach()} for u in range(nu)}
    return {"aggregated": aggregated}








def _filter_nonempty_users(sampled: list, test_user: int):
    """
    Keep only users with non-empty datasets. Return (filtered_list, new_test_idx).
    If the test user's dataset is empty, return (None, None).
    """
    filtered = []
    new_test = None
    for old_i, ds in enumerate(sampled):
        if len(ds) > 0:
            if old_i == test_user:
                new_test = len(filtered)
            filtered.append(ds)
    if new_test is None:
        return None, None
    return filtered, new_test


# --- OFF-CRLHF (Alg-1)
def runner_off_crlhf(sampled_f, test_idx_f, device,
                     kappa=2.0, lam=1e-3, delta=0.05, gamma_hat="auto", alpha=1.0, w=None):
    from off_crlhf import run_off_crlhf_gpu
    res = run_off_crlhf_gpu(
        test_user=test_idx_f,
        datasets=sampled_f,
        kappa=kappa, lam=lam, delta=delta,
        gamma_hat=gamma_hat, alpha=alpha, w=w, device=device
    )
    theta_agg = res["aggregated"][test_idx_f]["theta"]
    theta_raw = res["theta_hat"][test_idx_f]
    # safe telemetry access
    tele = res.get("telemetry", {})
    avg_deg = tele.get("avg_degree", float("nan"))
    N_agg  = res["aggregated"][test_idx_f]["N"]

    cos = float((theta_agg @ theta_raw) /
                (theta_agg.norm().clamp_min(1e-12) * theta_raw.norm().clamp_min(1e-12)))
    print(f"[adapter:off_crlhf] cos(θ̃,θ̂)={cos:.4f}  N_agg={N_agg}  avg_deg={avg_deg}")
    return theta_agg


# --- OFF-CRLHF2 (Alg-2)
def runner_off_crlhf2(sampled_f, test_idx_f, device,
                      kappa=2.0, lam=1e-3, lambda_a=1.0, delta=0.05, gamma_hat="auto", alpha=1.0, w=None):
    from off_crlhf import run_off_crlhf2_gpu
    print("runner", gamma_hat)
    res = run_off_crlhf2_gpu(
        test_user=test_idx_f,
        datasets=sampled_f,
        kappa=kappa, lam=lam, delta=delta,
        gamma_hat=gamma_hat, alpha=alpha, w=w, device=device
    )
    
    # --- sanity: test user's degree & own sample size
    deg_test = len(res.get("graph", {}).get(test_idx_f, []))
    N_agg    = res["aggregated"][test_idx_f]["N"]
    N_own    = len(sampled_f[test_idx_f])
    print(f"[adapter:off_crlhf2] deg_test={deg_test}  N_agg={N_agg}  N_own={N_own}")



    theta_agg = res["aggregated"][test_idx_f]["theta"]
    theta_raw = res["theta_hat"][test_idx_f]
    tele = res.get("telemetry", {})
    avg_deg = tele.get("avg_degree", float("nan"))
    N_agg  = res["aggregated"][test_idx_f]["N"]

    cos = float((theta_agg @ theta_raw) /
                (theta_agg.norm().clamp_min(1e-12) * theta_raw.norm().clamp_min(1e-12)))
    print(f"[adapter:off_crlhf2] cos(θ̃,θ̂)={cos:.4f}  N_agg={N_agg}  avg_deg={avg_deg}")
    return theta_agg


# --- KMEANS pooling variant
def runner_off_kmeans(sampled_f, test_idx_f, device,
                      num_clusters=8, kappa=2.0, lam=1e-3, lambda_a=1.0, delta=0.05, w=None):
    from off_crlhf import _run_kmeans_gpu
    res = _run_kmeans_gpu(
        datasets=sampled_f,
        test_user=test_idx_f,
        num_clusters=num_clusters,
        kappa=kappa, lam=lam, delta=delta,
        w=w, stats_kwargs={}, device=device   # <-- pass lambda_a, {"lambda_a": lambda_a}
    )
    theta_agg = res["aggregated"][test_idx_f]["theta"]
    theta_raw = res["theta_hat"][test_idx_f]
    tele = res.get("telemetry", {})
    N_agg = res["aggregated"][test_idx_f]["N"]

    cos = float((theta_agg @ theta_raw) /
                (theta_agg.norm().clamp_min(1e-12) * theta_raw.norm().clamp_min(1e-12)))
    print(f"[adapter:kmeans] cos(θ̃,θ̂)={cos:.4f}  N_agg={N_agg}  "
          f"avg_deg={tele.get('avg_degree', float('nan'))}")
    return theta_agg









def plot_gap_vs_fraction_auto(
    *,
    # ---- dataset inputs ----
    combined: dict | None = None,
    dataset_loader: callable | None = None,
    dataset_name: str | None = None,
    data_mode: str = "reddit",       # NEW: "reddit" (unchanged) or "synthetic"
    synth_users: int = 40,           # NEW
    synth_d: int = 256,              # NEW
    synth_pairs: int = 1500,         # NEW (must be >1000 to pass your filter)
    synth_beta: float = 1.0,         # NEW
    # ---- baselines ----
    baselines: list | None = None,      # [{"key","label","marker","runner"}]
    star_key: str = "mle",              # how to compute θ★ on ALL data

    # (keep whatever knobs you already had for your θ★ choice...)
    svd_rank: int | None = 16,
    svd_center: bool = True,
    svd_lam: float = 1.0,

    # ---- experiment knobs ----
    k: int = 10,                        # 1/k … k/k
    nr: int = 1,                        # repetitions
    seed: int = 5,
    frac_others_const: float = 0.5,

    # ---- output ----
    out_root: str = "outputs",
    out_folder: str = "OFFLINE_NR20",
    out_pickle: str = "offline_results.pkl",
    out_png: str = "gap_vs_size.png",
    ):
    import numpy as np, matplotlib.pyplot as plt, torch, pickle, math
    from pathlib import Path

    rng0 = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dv = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert 0.0 <= frac_others_const <= 1.0, "frac_others_const must be in [0,1]"

    if data_mode == "synthetic":
        star_key = "oracle"

    # ── load / normalize ─────────────────────────────────────────────
    if combined is None:
        if data_mode == "reddit":
            if dataset_loader is None:
                raise ValueError("Provide `combined` or `dataset_loader` for reddit mode.")
            combined, meta = dataset_loader(dataset_name, device=dv)   # <- now keep meta too
            meta = meta or {}
        elif data_mode == "synthetic":
            combined, meta = load_synthetic_pairwise(
                dataset_name,
                device=dv,
                n_users=synth_users,
                d=synth_d,
                pairs_per_user=synth_pairs,
                beta=synth_beta,
                n_clusters = 4,
                seed=seed,
            )
        else:
            raise ValueError("data_mode must be 'reddit' or 'synthetic'")





    from copy import deepcopy
    combined_full = deepcopy(combined)
    # === NEW: keep only users with >1000 pairs, and cap each to exactly 1000 ===
    MIN_KEEP = 1000
    filtered = {}
    kept_count = 0
    for u, (emb, pref) in combined.items():
        N = emb.size(0)
        if N > MIN_KEEP:
            # reproducible cap to exactly 1000 pairs
            idx_np = rng0.permutation(N)[:MIN_KEEP]
            idx = torch.as_tensor(idx_np, device=emb.device)
            filtered[u] = (emb.index_select(0, idx), pref.index_select(0, idx))
            kept_count += 1
    combined = filtered
    if kept_count == 0:
        raise ValueError("No users have more than 1000 pairs; nothing to run on.")
    print(f"[prep] kept users with >{MIN_KEEP} pairs: {kept_count} (each capped to {MIN_KEEP})")

    # users after filtering/capping
    user_ids = [u for u in combined if combined[u][0].size(0) > 0]
    if not user_ids:
        raise ValueError("No users with data after filtering/capping.")

    # (optional) any per-user normalization you want to keep
    for u in user_ids:
        emb, pref = combined[u]
        combined[u] = (emb, pref)  # unchanged; keep your current scaling

    # choose test user randomly among the filtered users (all have exactly 1000 now)
    test_wid = rng0.choice(user_ids)
    mode = "random_filtered"
    test_idx = user_ids.index(test_wid)
    print(f"[gap-curve] selection mode={mode}")

    emb_test, pref_test = combined[test_wid]
    d = emb_test.size(-1)
    print(f"[gap-curve] Test worker '{test_wid}'  prompts = {emb_test.size(0)}")  # should print 1000

    # helper: build (z,y) list expected by your runners
    # def make_ds(emb, pref, idx):
    #     return [((emb[i,0] - emb[i,1]).to(dv), int(pref[i].item() == 1)) for i in idx]



    if data_mode == "synthetic":
        # In synthetic, pref==1 means FIRST item wins (by your latest change).
        # Runners expect z = winner - loser (label mostly unused).
        def make_ds(emb, pref, idx):
            out = []
            for i in idx:
                win = 0 if int(pref[i].item()) == 1 else 1     # 1 ⇒ first wins
                z   = (emb[i, win] - emb[i, 1 - win]).to(dv)   # winner − loser
                out.append((z, 1))                              # y is a dummy (keeps API)
            return out
    else:
        # REDDIT: do EXACTLY what you had before (unchanged)
        def make_ds(emb, pref, idx):
            return [((emb[i,0] - emb[i,1]).to(dv), int(pref[i].item() == 1)) for i in idx]


    # ── θ★ computed ONCE on ALL data ─────────────────────────────────
    datasets_full = [make_ds(*combined[u], range(combined[u][0].size(0))) for u in user_ids]
    baseline_map = {b["key"]: b for b in (baselines or [])}

    if star_key == "svd":
        def _theta_star_svd_projected(comb, test_idx, rank=svd_rank, center=svd_center, lam=svd_lam):
            U = len(user_ids); dloc = d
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
            emb, pref = comb[test_wid]
            y = (pref == 1).long().to(dv); idx = torch.arange(emb.size(0), device=dv)
            z = emb.to(dv)[idx, y] - emb.to(dv)[idx, 1 - y]
            I = torch.eye(dloc, device=dv)
            theta_u = torch.linalg.solve(lam*I + z.t() @ z, z.sum(0))
            theta_p = (theta_u @ V) @ V.t()
            return theta_p
        theta_star = _theta_star_svd_projected(combined, test_idx)

    elif star_key in ("mle", "peruser_mle", "peruser_logit"):
        theta_star = _theta_star_peruser_mle(combined_full, test_idx, lam=svd_lam, device=dv, mode="peruser")

    elif star_key == "oracle":
        if data_mode != "synthetic":
            raise ValueError("`star_key='oracle'` is only valid with `data_mode='synthetic'`.")
        theta_star = meta["theta_true"][test_wid].to(dv)

    else:
        if star_key not in baseline_map:
            raise ValueError(f"`star_key={star_key}` not in baselines.")
        theta_star = baseline_map[star_key]["runner"](datasets_full, test_idx, dv)

    theta_star = theta_star.to(dv)
    # (keep your normalization choices for θ★ / φ_all / θ̂ as-is)
    φ_all = emb_test.to(dv)
    N_eval = φ_all.size(0)
    eval_idx = torch.arange(N_eval, device=dv)

    def compute_gap(theta_hat: torch.Tensor) -> float:
        θh = theta_hat.to(dv)
        z_star = φ_all @ theta_star
        a_star = z_star.argmax(1)
        z_hat  = φ_all @ θh
        a_hat  = z_hat.argmax(1)
        u_star = (φ_all[eval_idx, a_star] @ theta_star)
        u_hat  = (φ_all[eval_idx, a_hat ] @ theta_star)
        gap = (u_star - u_hat).mean().item()
        return 0.0 if (-1e-7 < gap < 0) else float(gap)

    # ── FRACTIONS (still nested, now over exactly 1000 pairs per user) ────────
    fracs = [j / k for j in range(1, k + 1)]
    # fracs = [0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    fracs = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    all_gaps = {b["key"]: [] for b in (baselines or [])}
    out_dir = Path(out_root) / out_folder; out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_pickle
    print("Saving results to", out_path)

    for rep in range(nr):
        # fixed permutation per user for THIS repetition (over the capped 1000)
        perm = {}
        for uid in user_ids:
            N = combined[uid][0].size(0)  # == 1000
            perm[uid] = rng0.permutation(N)
        run_gaps = {b["key"]: [] for b in (baselines or [])}

        # # test user uses varying frac; others use fixed frac_others_const
        # def build_sampled(frac: float):
        #     sampled = []
        #     for uid in user_ids:
        #         N = combined[uid][0].size(0)  # 1000
        #         if uid == test_wid:
        #             n_keep = max(1, int(math.ceil(frac * N)))
        #         else:
        #             n_keep = int(math.ceil(frac_others_const * N))
        #         idx = perm[uid][:n_keep] if n_keep < N else perm[uid]
        #         sampled.append(make_ds(*combined[uid], idx))
        #     return sampled


        ## helper builds the dataset for a given fraction using PREFIXES only
        def build_sampled(frac: float):
            sampled = []
            for uid in user_ids:
                N = combined[uid][0].size(0)
                n_keep = max(1 if uid == test_wid else 0, int(math.ceil(frac * N)))
                idx = perm[uid][:n_keep] if n_keep < N else perm[uid]
                sampled.append(make_ds(*combined[uid], idx))
            return sampled
        for frac in fracs:
            sampled = build_sampled(frac)

            # filter empties & remap test index
            sampled_f, test_idx_f = [], None
            for i, ds in enumerate(sampled):
                if len(ds) > 0:
                    if i == test_idx: test_idx_f = len(sampled_f)
                    sampled_f.append(ds)
            if test_idx_f is None:
                for b in (baselines or []): run_gaps[b["key"]].append(float("nan"))
                continue

            for b in (baselines or []):
                try:
                    if b["key"] == 'off_crlhf2':
                        θ_hat = b["runner"](sampled_f, test_idx_f, dv, gamma_hat = "auto")
                    else:
                        θ_hat = b["runner"](sampled_f, test_idx_f, dv)
                    run_gaps[b["key"]].append(compute_gap(θ_hat))
                    # right after: θ_hat = b["runner"](sampled_f, test_idx_f, dv)
                    with torch.no_grad():
                        cos = torch.nn.functional.cosine_similarity(theta_star[None], θ_hat[None], dim=1).item()
                        z_star = (φ_all @ theta_star); a_star = z_star.argmax(1)
                        z_hat  = (φ_all @ θ_hat);      a_hat  = z_hat.argmax(1)
                        agree = (a_star == a_hat).float().mean().item()
                    print(f"[dbg:{b['key']}] frac={frac:.2f}  cos(θ★,θ̂)={cos:.4f}  agree={agree:.4f}  gap={run_gaps[b['key']][-1]:.6g}")

                except Exception as e:
                    print(f"[baseline:{b['key']}] failed at frac={frac}: {e}")
                    run_gaps[b["key"]].append(float("nan"))
                
        for key in all_gaps: all_gaps[key].append(run_gaps[key])

        with out_path.open("wb") as f:
            pickle.dump(
                {"meta": {"nr": nr, "fracs": fracs, "test_wid": test_wid, "star_key": star_key},
                 **{f"all_gaps_{b['key']}": all_gaps[b['key']] for b in (baselines or [])}}, f
            )
        print(f"  wrote {out_path.resolve()}")

    # ── plot ─────────────────────────────────────────────────────────
    plt.figure(figsize=(8, 4)); x_vals = [f*100 for f in fracs]
    for b in (baselines or []):
        runs = np.array(all_gaps[b["key"]], dtype=float)
        if runs.size == 0 or np.all(np.isnan(runs)): continue
        mean_gap, std_gap = np.nanmean(runs, 0), np.nanstd(runs, 0)
        plt.plot(x_vals, mean_gap, marker=b["marker"], lw=2, label=f"{b['label']}")
        plt.fill_between(x_vals, mean_gap - std_gap, mean_gap + std_gap, alpha=0.30)
    plt.xlabel("% of each worker's data used (nested)"); plt.ylabel("Gap  J(θ★) − J(θ̂)")
    plt.title(f"Monotone fractions w/ fixed θ★ | test {test_wid}")
    plt.grid(True, which="both", ls="--", lw=.4); plt.minorticks_on(); plt.tight_layout()
    plt.legend()
    plot_path = Path(out_root) / out_png; plt.savefig(plot_path, dpi=300); print("Figure saved to", plot_path.resolve())
    plt.show()








# ------------------------------------------------ timer helper
@contextmanager
def tic(msg: str):
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record(); yield; t1.record(); torch.cuda.synchronize()
    print(f"[TIMER] {msg:34s}: {t0.elapsed_time(t1)/1e3:7.3f} s")


def make_ds_unrotated_idx(emb, pref, idx, device):
    # z = φ_first − φ_second ; y = 1 iff first preferred
    return [((emb[i,0] - emb[i,1]).to(device), int(pref[i].item() == 1)) for i in idx]

def make_ds_unrotated_all(emb, pref, device):
    N = emb.size(0)
    return [((emb[i,0] - emb[i,1]).to(device), int(pref[i].item() == 1)) for i in range(N)]



def wrapper(
    pkl_path: str="data/worker_pairs_roberta_full.pkl",
    offline_frac: float = 0.5,
    tau: int = 100,
    *,
    # ── NEW: data source switch ────────────────────────────────────────────
    data_mode: str = "synthetic",            # "reddit" (default) or "synthetic"

    # ── NEW: synthetic knobs (ignored in reddit mode) ──────────────────────
    synth_users: int = 40,
    synth_d: int = 128,
    synth_pairs: int = 10000,              # keep >1000 so MIN_KEEP downstream is fine
    synth_beta: float = 8.0,
    synth_seed: int = 5,
    n_clusters: int | None = None,        # if None, each user gets own θ★
    cluster_sizes: list[int] | None = None,  # optional explicit sizes summing to synth_users
    synth_noise_scale: float = .1,
    synth_noise: bin = True,
    synth_sample_size_list: list[int] | None = None
    ):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on", device)

    # ---------------------------------------------------------------------
    # 0) Load data as (combined, ...) so the rest of the code is identical
    #    combined[wid] = (emb, pref)
    #        emb  : (N,2,d) float32
    #        pref : (N,)    int64   (1 ⇒ FIRST item preferred)
    # ---------------------------------------------------------------------
    if data_mode == "reddit":
        with tic("load pickle"):
            raw = pickle.load(open(pkl_path, "rb"))   # {wid:{train,eval}}
            worker_ids = list(raw)

        # build `combined` exactly like your current code
        combined = {}
        sizes = []
        for wid in worker_ids:
            emb_parts, pref_parts, n_total = [], [], 0
            for split in ("train", "eval"):
                if split in raw[wid]:
                    emb = to_pair_tensor(raw[wid][split]["emb"])  # (N,2,d)
                    if emb.numel() == 0:
                        continue
                    pref = raw[wid][split]["pref"]
                    emb_parts.append(emb)
                    pref_parts.append(pref)
                    n_total += emb.size(0)
            if n_total == 0:
                continue
            combined[wid] = (torch.cat(emb_parts, 0), torch.cat(pref_parts, 0))
            sizes.append((wid, n_total))

        if len(sizes) < 10:
            raise ValueError(f"Need ≥10 workers with data, only found {len(sizes)}.")

        # keep worker_ids from the pickle (as before)
        worker_ids = list(combined.keys())

    elif data_mode == "synthetic":
        # clustered synthetic (exact same shapes/dtypes as reddit)
        combined, meta = load_synthetic_pairwise(
            None,
            device=device,
            n_users=synth_users,
            d=synth_d,
            pairs_per_user=synth_pairs,
            beta=synth_beta,
            seed=synth_seed,
            n_clusters=n_clusters,
            noise = synth_noise,
            noise_scale = synth_noise_scale,
            sample_size_list = synth_sample_size_list,
            # cluster_sizes=cluster_sizes,
        )
        worker_ids = list(combined.keys())
        sizes = [(wid, combined[wid][0].size(0)) for wid in worker_ids]
        if len(sizes) < 10:
            raise ValueError(f"Need ≥10 workers with data, only found {len(sizes)}.")
    else:
        print(data_mode)
        raise ValueError("data_mode must be 'reddit' or 'synthetic'.")

    # ---------- pick test worker (random from top-10 by total samples) ----
    sizes.sort(key=lambda x: x[1], reverse=True)
    top10 = [wid for wid, _ in sizes[:10]]
    # test_wid = random.choice(top10)
    # or if you want the largest, uncomment next line (as in your snippet)
    test_wid = sizes[0][0]
    test_idx = worker_ids.index(test_wid)
    emb_all, pref_all = combined[test_wid]
    print(
        f"Selected test worker {test_wid!r} with {combined[test_wid][0].size(0)} pairs "
        f"(rank {top10.index(test_wid)+1} in top-10)."
    )

    # ---------- offline / online split (all workers) ----------------------
    rng = np.random.default_rng(np.random.randint(0, 100))
    datasets: List[Sequence[Tuple[torch.Tensor, int]]] = []
    full_pool = pref_pool = None
    idx_onl_test = None

    for wid in worker_ids:
        emb, pref = combined[wid]
        N_w = emb.size(0)
        perm = rng.permutation(N_w)
        n_off = max(1, int(N_w * offline_frac))   # at least one pair

        idx_off = perm[:n_off]               # offline
        idx_onl = perm[n_off:]               # online

        # Your existing helpers; orientation unchanged.
        datasets.append(make_ds_unrotated_idx(emb, pref, idx_off, device))

        if wid == test_wid:
            idx_onl_test = idx_onl
            full_pool = emb[idx_onl].to(device)                    # (K,2,d)
            pref_pool = (pref[idx_onl_test].to(device) == 1).long()  # (K,)
    assert full_pool is not None and pref_pool is not None

    # ---------- θ★ oracle via Off-CRLHF2 on *all* data --------------------
    with tic("θ★ Off-CRLHF2-GPU (all prompts)"):
        datasets_full = []
        for wid in worker_ids:
            emb, pref = combined[wid]
            datasets_full.append(make_ds_unrotated_all(emb, pref, device))

        # data-dependent dims/sizes (avoid hard-coding)
        d = combined[test_wid][0].size(-1)
        N_off_all = sum(len(ds) for ds in datasets_full)  # total pairs in full data
        delta = 0.05

        # --- your hyper-params (kept as in your code; adjust if you like) ---
        lam = 1e-3
        # gamma_hat = 30.0 
        gamma_hat = "auto"
        alpha = 1.0
        kappa = 2

        off_full = run_off_crlhf2_gpu(
            test_user=test_idx,
            datasets=datasets_full,
            kappa=kappa,
            lam=lam,
            gamma_hat=gamma_hat,
            alpha=alpha,
            device=device,
        )
        theta_star = off_full["aggregated"][test_idx]["theta"]   # on device

    print(
        "tau =", tau,
        "| online pool =", full_pool.size(0),
        "| offline sets =", len(datasets[test_idx]),
        "| datasets_full =", len(datasets_full[test_idx])
    )

    # ---------- run Hybrid-CRLHF ------------------------------------------
    with tic("Hybrid-CRLHF"):
        d = combined[test_wid][0].size(-1)
        N_off_cur = sum(len(ds) for ds in datasets)  # total offline pairs we actually use
        delta = 0.05

        lam = 1e-3
        # gamma_hat = 30.0
        gamma_hat = "auto"
        alpha = 1.0
        kappa = 2

        result = run_hybrid_gpu(
            test_user=test_idx,
            datasets=datasets,
            tau=min(tau, len(full_pool)),
            lam=lam,
            full_pool=full_pool,
            pref_pool=pref_pool,
            offline_variant="crlhf2",
            device=device,
            gamma_hat=gamma_hat,
            alpha=alpha,
            kappa=kappa
        )
    theta_hist = [torch.tensor(t) for t in result["theta_history"]]

    # ---------- Random baseline -------------------------------------------
    with tic("Random-CRLHF"):
        random_result = run_random_gpu(
            test_user=test_idx,
            datasets=datasets,
            tau=min(tau, len(full_pool)),
            full_pool=full_pool,
            pref_pool=pref_pool,
            offline_variant="crlhf2",
            lam=lam,
            device=device,
            gamma_hat=gamma_hat,
            alpha=alpha,
            kappa=kappa
        )
    theta_hist_random = [torch.tensor(t) for t in random_result["theta_history"]]

    # ---------- Online-only baseline --------------------------------------
    with tic("Online-CRLHF"):
        online_result = run_hybrid_gpu(
            test_user=test_idx,
            datasets=datasets,
            tau=min(tau, len(full_pool)),
            full_pool=full_pool,
            pref_pool=pref_pool,
            offline_variant="none",
            lam=lam,
            device=device,
            gamma_hat=gamma_hat,
            alpha=alpha,
            kappa=kappa
        )
    theta_hist_online = [torch.tensor(t) for t in online_result["theta_history"]]

    # ---------- gap & cosine ----------------------------------------------
    theta_stack        = torch.stack(theta_hist).to(device)          # (T+1 , d)
    theta_stack_random = torch.stack(theta_hist_random).to(device)   # (T+1 , d)
    theta_stack_online = torch.stack(theta_hist_online).to(device)   # (T+1 , d)

    theta_ref  = theta_star.to(device)                    # oracle θ★
    pairs = emb_all.to(device)                            # (N, 2, d)
    idx   = torch.arange(pairs.size(0), device=device)

    v_star  = pairs @ theta_ref        # (N,2)
    a_star  = v_star.argmax(dim=1)
    cosines, gaps, gaps_random, gaps_online = [], [], [], []

    for t in range(theta_stack.size(0)):
        mean_theta        = theta_stack[t]
        mean_theta_random = theta_stack_random[t]
        mean_theta_online = theta_stack_online[t]

        # cosine (debug use)
        cos = (theta_ref @ mean_theta) / (
            torch.norm(theta_ref) * torch.norm(mean_theta)
        )
        cosines.append(cos.item())

        v_mean        = pairs @ mean_theta
        v_mean_random = pairs @ mean_theta_random
        v_mean_online = pairs @ mean_theta_online

        a_mean        = v_mean.argmax(dim=1)
        a_mean_random = v_mean_random.argmax(dim=1)
        a_mean_online = v_mean_online.argmax(dim=1)

        score_star        = (pairs[idx, a_star]        @ theta_ref)
        score_mean        = (pairs[idx, a_mean]        @ theta_ref)
        score_mean_rand   = (pairs[idx, a_mean_random] @ theta_ref)
        score_mean_online = (pairs[idx, a_mean_online] @ theta_ref)

        gaps.append(        0.1 * (score_star - score_mean       ).mean().item())
        gaps_random.append( 0.1 * (score_star - score_mean_rand  ).mean().item())
        gaps_online.append( 0.1 * (score_star - score_mean_online).mean().item())

    # smooth a bit, as before
    window = 5
    gaps        = np.convolve(gaps,        np.ones(window)/window, mode='valid')
    gaps_online = np.convolve(gaps_online, np.ones(window)/window, mode='valid')
    gaps_random = np.convolve(gaps_random, np.ones(window)/window, mode='valid')

    return gaps, gaps_random, gaps_online




def mean_std_gpu(vecs: list[list[float | int]],
                 device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """
    vecs  – list of 1-D Python lists (all same length, e.g. 5×100)
    Returns (μ, σ)  each a 1-D torch tensor on `device`, size = len(vecs[0])
    """
    dv   = torch.device(device if torch.cuda.is_available() else "cpu")
    mat  = torch.tensor(vecs, dtype=torch.float32, device=dv)   # (B, d)
    mean = mat.mean(dim=0)                                      # (d,)
    std  =  mat.std(dim=0, unbiased=False)                      # (d,)
    return mean, std 

baselines = [
    {"key": "off_crlhf2", "label": r"Off-C$^{2}$PL", "marker": "s",
     "runner": lambda ds, ti, dv, gamma_hat: runner_off_crlhf2(ds, ti, dv, kappa=2.0, lam=1, lambda_a=1.0,
                                                    delta=0.05, gamma_hat=gamma_hat, alpha=.1)},
    {"key": "kmeans", "label": r"KMeans", "marker": "v",
     "runner": lambda ds, ti, dv: runner_off_kmeans(ds, ti, dv, num_clusters=8, kappa=2.0, lam=1)},
    {
        "key": "dbscan",
        "label": r"Off-DBSCAN",
        "marker": "d",
        "runner": lambda sampled, tidx, device: run_off_dbscan_adapter(
            sampled=sampled,
            test_user=tidx,
            eps=0.6,
            min_samples=5,
            lam=1e-3,
            C1=1.0,
            ni=1,
            device=device,
            dbscan_cls=OffDBSCAN_improve,   # <-- pass the class explicitly
        )["aggregated"][tidx]["theta"],
    },
    {
        "key": "linucb",
        "label": r"Pessimistic MLE (pooled)",
        "marker": "*",
        "runner": lambda sampled, tidx, device: run_off_linucb_pooled_adapter(
            sampled=sampled, test_user=tidx, lam=1e-3, device=device
        )["aggregated"][tidx]["theta"],
    },
    {
        "key": "linucb_ind",
        "label": r"Pessimistic MLE (per-user)",
        "marker": "p",
        "runner": lambda sampled, tidx, device: run_off_linucb_ind_adapter(
            sampled=sampled, test_user=tidx, lam=1e-3, device=device
        )["aggregated"][tidx]["theta"],
    },
    {
        "key": "linucb_neighbor",
        "label": r"Pessimistic MLE (neighbor)",
        "marker": "v",
        "runner": lambda sampled, tidx, device: run_off_linucb_neighbor_adapter(
            sampled=sampled, test_user=tidx, lam=1e-3,
            alpha=1.0, delta=0.1, C1=1.0, neighbor_k=10, device=device
        )["aggregated"][tidx]["theta"],
    },
]

