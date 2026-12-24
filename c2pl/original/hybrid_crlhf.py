"""Hybrid‑CRLHF (Algorithm‑3) – **full‑GPU** variant.

* Uses **run_off_crlhf_gpu / run_off_crlhf2_gpu** for the offline phase.
* Keeps θ̃₀ and M̃₀ on the same CUDA device and never converts to NumPy
  until the very end (only for the public return dict).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import math
from off_crlhf import (
    run_off_crlhf_gpu,
    run_off_crlhf2_gpu,
    mle_logistic_regression,
    info_matrix, 
    beta_tilde,
)

# aliases -------------------------------------------------------------
PrefSample = Tuple[torch.Tensor, int]          # (d,) , 0/1
FullPool   = torch.Tensor                      # (K,2,d)

# ---------------------------------------------------------------------
# batched informative‑pair selection (same as before, GPU‑safe)
# ---------------------------------------------------------------------

# def select_pair(M_inv: torch.Tensor, pool: FullPool):
#     z      = pool[:, 0] - pool[:, 1]                 # (K,d)
#     scores = (z @ M_inv) * z
#     idx    = torch.argmax(scores.sum(1)).item()      # best index
#     return z[idx], idx                               # ← return idx too


def select_pair(M_inv: torch.Tensor, pool: torch.Tensor):
    Z = pool[:, 0, :] - pool[:, 1, :]              # (K,d)
    gain = (Z @ M_inv) * Z                         # elementwise
    idx  = int(gain.sum(1).argmax())               # maximize ||z||_{M^{-1}}^2
    return Z[idx], idx


@torch.no_grad()
def select_pair_fisher(
    M_inv: torch.Tensor,         # (d,d)
    pool: torch.Tensor,          # (K,2,d)
    theta_t: torch.Tensor,       # (d,)
    beta_btl: float,             # data-generation β (temperature)
    subset_size: int = 512,
    g: torch.Generator | None = None,
):
    device = pool.device
    K = pool.size(0)
    if subset_size and subset_size < K:
        idxs = torch.randint(K, (subset_size,), generator=g, device=device)
        cand = pool[idxs]
    else:
        idxs = torch.arange(K, device=device)
        cand = pool

    Z = cand[:, 0, :] - cand[:, 1, :]                 # [S, d]
    # Fisher weight for logistic/BTL: p(1-p), where p = σ(β z·θ)
    logits = beta_btl * (Z @ theta_t)                 # [S]
    p = torch.sigmoid(logits)
    w = (p * (1.0 - p)).clamp_min(1e-6)               # avoid zeroing out

    quad = torch.sum((Z @ M_inv) * Z, dim=1)          # [S]
    scores = w * quad                                 # Fisher-weighted variance

    j = torch.argmax(scores)
    best_local = j.item()
    best_idx   = idxs[best_local].item()
    return best_idx, scores[best_local].item(), scores.median().item()



def select_pair_ucb(theta_t, M_inv, pool, beta_t):
    """
    Pick the pair with the smallest UCB-style score.
    Returns (best_z, best_idx).
    """
    with torch.no_grad():
        Z = pool[:, 0, :] - pool[:, 1, :]          # (K, d)

        # ‖z‖_{M⁻¹}
        tmp   = Z @ M_inv                          # (K, d)
        quad  = (tmp * Z).sum(dim=1)               # (K,)
        uncert = torch.sqrt(quad.clamp(min=1e-12))

        probs  = torch.sigmoid(Z @ theta_t)        # (K,)
        score  = torch.abs(probs - 0.5) - beta_t * uncert

        best_idx = int(torch.argmin(score))
        best_z   = Z[best_idx]
    return best_z, best_idx


def sample_label_from_logistic(theta: torch.Tensor, z: torch.Tensor, rng: Optional[torch.Generator]=None) -> torch.Tensor:
    """Return y in {0,1} with P[y=1]=sigmoid(theta^T z). Use only if you *simulate* labels."""
    p = torch.sigmoid(z @ theta)
    if rng is None:
        return torch.bernoulli(p).to(dtype=torch.long)
    u = torch.rand((), generator=rng, device=z.device)
    return (u < p).to(dtype=torch.long)

# ---------------------------------------------------------------------
# main driver
# ---------------------------------------------------------------------

def run_hybrid_gpu(
    *,
    test_user     : int,
    datasets      : List[Sequence[PrefSample]],
    tau           : int,
    full_pool     : FullPool,            # (K,2,d)
    pref_pool     : torch.Tensor,        # (K,) 0/1 aligned with full_pool
    offline_variant : str = "crlhf2",    # "crlhf" | "crlhf2"
    lambda_a      : Optional[float] = None,
    # hyper-params
    lam=.01, kappa=.05, alpha=.1, delta=.05, gamma_hat=.001,
    device: str | torch.device = "cuda",
    ) -> Dict[str,Any]:

    dv = torch.device(device if torch.cuda.is_available() else "cpu")

    # --- 1) offline warm-start -------------------------------------------
    off_args=dict(test_user=test_user,datasets=datasets,kappa=kappa,
                  lam=lam,delta=delta,gamma_hat=gamma_hat,alpha=alpha,device=dv)

    theta_hist = []           # store θ̂^n after each active refit
    lammin_hist = []          # store λ_min(M^n)
    # 1) Offline warm-start --------------------------------------------------
    if offline_variant == "none":
        # --- no clustering, no initial data ---------------------------------
        d = full_pool.size(-1)
        offline   = {}                               # keep sentinel
        theta_t   = torch.zeros(d, device=dv)        # θ₀ = 0
        M_inv     = (kappa / lam) * torch.eye(d, device=dv)  # inverse of λ/κ·I
        offline_Z = torch.empty((0, d), device=dv)   # empty tensors for refit
        offline_Y = torch.empty(0,      device=dv)
        lam_mins = [torch.linalg.eigvalsh(torch.linalg.inv(M_inv)).min().item()]
        offline = {
        "graph": {test_user: []},        # single-node graph
        "aggregated": {
            test_user: {
                "theta": theta_t,        # so later code can read it
                "M":     torch.linalg.inv(M_inv)
            }
        }
    }
    else:
        # ---------- run the chosen offline variant on GPU -------------------
        off_args = dict(
            test_user=test_user, datasets=datasets,
            kappa=kappa, lam=lam, delta=delta,
            gamma_hat=gamma_hat, alpha=alpha, device=dv,
        )
        if offline_variant == "crlhf2":
            # if lambda_a is None:
            #     raise ValueError("lambda_a must be provided for Off-CRLHF2")
            # off_args["lambda_a"] = lambda_a
            offline = run_off_crlhf2_gpu(**off_args)
        elif offline_variant == "crlhf":
            offline = run_off_crlhf_gpu(**off_args)
        else:
            raise ValueError("offline_variant must be 'crlhf2', 'crlhf', or 'none'")
        neigh = [test_user] + offline["graph"][test_user]
        offline_pairs = [p for u in neigh for p in datasets[u]]
        offline_Z = torch.stack([p[0] for p in offline_pairs]).to(dv)
        offline_Y = torch.tensor([p[1] for p in offline_pairs], dtype=torch.float32, device=dv)
    # ─────────────────────────────────────────────────────────────────────────
    # 1.  use ACTUAL aggregated offline data   (already fixed)                │
    # ─────────────────────────────────────────────────────────────────────────

    d = offline_Z.size(1)              
    w = torch.zeros(d, device=dv)         
    theta_t  = offline["aggregated"][test_user]["theta"].to(dv)
    M        = offline["aggregated"][test_user]["M"].to(dv)
    M_inv    = torch.linalg.inv(M)

    # NEW
    M_offline   = M.clone().detach()        # \hat M_u  (do not mutate later)
    theta_off   = theta_t.clone().detach()  # \hat \theta_u
    lam_off     = torch.linalg.eigvalsh(M_offline).min().item()  # \lambda_min(\hat M_u)


    lam_min = torch.linalg.eigvalsh(M).min().item() # scalar
    S_weight_off = d * lam_min
    S_weight = d * lam_min
    S_theta = S_weight * theta_t.clone()
    theta_bar = theta_t.clone()
    theta_bar_hist = [theta_bar]

    active: List[PrefSample] = []            # list of (z,y) collected so far

    K         = full_pool.size(0)
    pool      = full_pool.to(dv)
    pref_pool = pref_pool.to(dv)
    for t in range(min(tau, K)):
        # ----------- compute β_t from sizes we already know -------------
        n_samples = offline_Z.size(0) + len(active)      # current |D_t|
        d         = offline_Z.size(1)                    # feature dim
        # beta_t = beta_tilde(n_samples, d, lam=lam, kappa=kappa, U=1, delta=delta)
        beta_t = math.sqrt(
            d * math.log1p(4 * n_samples / (lam * d)) +       #  no κ here
            2 * math.log(2.0 / delta)
        ) + math.sqrt(lam)            #  also no κ here

        # (1) pure information-gain selection (already correct)
        # z_tmp, idx = select_pair(M_inv, pool)
        idx, _, _ = select_pair_fisher(M_inv, pool, theta_t, beta_btl=8)
        phi_a, phi_ap = pool[idx, 0], pool[idx, 1]
        z = phi_a - phi_ap

        # (2) get ground-truth label in {0,1}
        true_pref = int(pref_pool[idx].item())             # 0 or 1

        # (3) enforce *one* convention: z = φ(a) - φ(a'), label y ∈ {0,1}
        y = true_pref                                      # keep as {0,1}

        # (4) record active sample
        active.append((z.clone(), y))


        # drop the queried row
        mask = torch.ones(len(pool), dtype=torch.bool, device=dv)
        mask[idx] = False
        pool, pref_pool = pool[mask], pref_pool[mask]

        # ----------- refit and update M --------------------------------
        Z_pool = torch.cat([offline_Z] + [a[0][None] for a in active])
        Y_pool = torch.cat([offline_Y,
                            torch.tensor([a[1] for a in active],
                                        dtype=torch.float32, device=dv)])

        # # Build/update Gramian for the *current* dataset (offline + active)
        # M     = info_matrix(Z_pool, lam, kappa)    # ≈ (lam/kappa)I + Σ zz^T
        # M_inv = torch.linalg.inv(M)


        M += torch.outer(z, z)
        M_inv = torch.linalg.inv(M)

        # Refit θ̂ on the same dataset (logistic MLE with ℓ2=lam)
        theta_t = mle_logistic_regression(Z_pool, Y_pool, lam)

        # Log histories *after* we have the new M and θ̂^n
        theta_hist.append(theta_t.clone())
        lammin_hist.append(torch.linalg.eigvalsh(M).min().item())
        theta_bar_hist.append(theta_t.clone())

    # # --------------- finalize (Eq. 15) after the active loop ---------------
    # lamN    = lammin_hist[-1]
    # thetaN  = theta_hist[-1]
    # num     = d * lamN * thetaN + torch.stack(theta_hist, dim=0).sum(0)   # θ̂^1..θ̂^N
    # den     = d * lamN + len(theta_hist)
    # theta_final = num / den

    # NEW
    num = lam_off * theta_off + torch.stack(theta_hist, dim=0).sum(0)
    den = lam_off + len(theta_hist)
    theta_final = num / den


    # theta_bar_hist.append(theta_final.clone())

    # -----------------------------------------------------------
    return {**offline,
        "theta_history": [t.cpu().numpy() for t in theta_bar_hist],  # smoothed
        # "theta_final"  : theta_bar_hist[-1].cpu().numpy(),           # θ̄_T
        "theta_final"  : theta_final,
        "active_samples": [(z.cpu().numpy(), y) for z, y in active]}





# ---------------------------------------------------------------------------
# random_active_crlhf.py
# ---------------------------------------------------------------------------

import torch, math, random
from typing import List, Sequence, Tuple, Dict, Any, Optional

PrefSample = Tuple[torch.Tensor, int]   # (z , y)  where z = φ₁–φ₂
FullPool   = torch.Tensor               # (K,2,d)


def run_random_gpu(
    *,
    test_user: int,
    datasets: List[Sequence[PrefSample]],
    tau: int,
    full_pool: FullPool,                # (K,2,d)
    pref_pool: torch.Tensor,            # (K,) 0/1 aligned with full_pool
    offline_variant: str = "crlhf2",    # "none" | "crlhf" | "crlhf2"
    lambda_a: Optional[float] = None,
    # hyper-params
    lam=.01, kappa=.05, alpha=.1, delta=.05, gamma_hat=.001,
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:

    dv = torch.device(device if torch.cuda.is_available() else "cpu")

    # --- 1) offline warm-start -------------------------------------------
    off_args=dict(test_user=test_user,datasets=datasets,kappa=kappa,
                  lam=lam,delta=delta,gamma_hat=gamma_hat,alpha=alpha,device=dv)


    # 1) Offline warm-start --------------------------------------------------
    if offline_variant == "none":
        # --- no clustering, no initial data ---------------------------------
        d = full_pool.size(-1)
        offline   = {}                               # keep sentinel
        theta_t   = torch.zeros(d, device=dv)        # θ₀ = 0
        M_inv     = (kappa / lam) * torch.eye(d, device=dv)  # inverse of λ/κ·I
        offline_Z = torch.empty((0, d), device=dv)   # empty tensors for refit
        offline_Y = torch.empty(0,      device=dv)
        lam_mins = [torch.linalg.eigvalsh(torch.linalg.inv(M_inv)).min().item()]
        offline = {
        "graph": {test_user: []},        # single-node graph
        "aggregated": {
            test_user: {
                "theta": theta_t,        # so later code can read it
                "M":     torch.linalg.inv(M_inv)
            }
        }
    }
    else:
        # ---------- run the chosen offline variant on GPU -------------------
        off_args = dict(
            test_user=test_user, datasets=datasets,
            kappa=kappa, lam=lam, delta=delta,
            gamma_hat=gamma_hat, alpha=alpha, device=dv,
        )
        if offline_variant == "crlhf2":
            # if lambda_a is None:
            #     raise ValueError("lambda_a must be provided for Off-CRLHF2")
            # off_args["lambda_a"] = lambda_a
            offline = run_off_crlhf2_gpu(**off_args)
        elif offline_variant == "crlhf":
            offline = run_off_crlhf_gpu(**off_args)
        else:
            raise ValueError("offline_variant must be 'crlhf2', 'crlhf', or 'none'")
        
    # ─────────────────────────────────────────────────────────────────────────
    # 1.  use ACTUAL aggregated offline data   (already fixed)                │
    # ─────────────────────────────────────────────────────────────────────────
    neigh = [test_user] + offline["graph"][test_user]
    offline_pairs = [p for u in neigh for p in datasets[u]]
    offline_Z = torch.stack([p[0] for p in offline_pairs]).to(dv)
    offline_Y = torch.tensor([p[1] for p in offline_pairs], dtype=torch.float32, device=dv)
    d = offline_Z.size(1)              
    w = torch.zeros(d, device=dv)         
    theta_t  = offline["aggregated"][test_user]["theta"].to(dv)
    M        = offline["aggregated"][test_user]["M"].to(dv)
    M_inv    = torch.linalg.inv(M)
    lam_min = torch.linalg.eigvalsh(M).min().item() # scalar
    S_weight_off = d * lam_min
    S_weight = d * lam_min
    S_theta = S_weight * theta_t.clone()
    theta_bar = theta_t.clone()
    theta_bar_hist = [theta_bar]

    active: List[PrefSample] = []            # list of (z,y) collected so far

    K         = full_pool.size(0)
    pool      = full_pool.to(dv)
    pref_pool = pref_pool.to(dv)
    g = torch.Generator(device=dv)           # deterministic if wanted
    for _ in range(min(tau, pool.size(0))):
        # --- pick a random index each round -------------------------------
        idx = torch.randint(pool.size(0), (1,), generator=g, device=dv).item()

        z = pool[idx, 0] - pool[idx, 1]      # (d,)
        y = int(pref_pool[idx].item())

        # remove queried pair from the pool
        pool      = torch.cat([pool[:idx],      pool[idx+1:]], 0)
        pref_pool = torch.cat([pref_pool[:idx], pref_pool[idx+1:]], 0)

        # refit θ_t on offline ∪ active (MLE)
        offline_Z = torch.cat([offline_Z, z.unsqueeze(0)], 0)
        offline_Y = torch.cat([offline_Y, torch.tensor([y], device=dv)])

        theta_t = mle_logistic_regression(offline_Z, offline_Y, lam)
        theta_bar_hist.append(theta_t.clone())

    # final smoothed θ̄ = simple average (no info-weighting in random baseline)
    theta_final = torch.stack(theta_bar_hist).mean(0)

    return {
        **offline,                        # keep clustering graph etc.
        "theta_history": [t.cpu().numpy() for t in theta_bar_hist],
        "theta_final":   theta_final.cpu().numpy(),
    }
