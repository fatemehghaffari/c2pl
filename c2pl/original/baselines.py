# baselines.py  — GPU-only adapters
# Works end-to-end on CUDA; fails fast if no GPU.
import torch
from typing import List, Tuple

Pair = Tuple[torch.Tensor, int]  # (z, y) where z is (d,) tensor; y in {0,1}

def _dv(device):
    if isinstance(device, str):
        return torch.device(device)
    return device

@torch.no_grad()
def _build_ridge_stats_torch(
    sampled: List[List[Pair]], lam: float, device: str | torch.device = "cuda"
):
    """
    Build per-user ridge stats entirely on GPU:
      S_u = lam*I + Z_u^T Z_u,   b_u = Z_u^T r_u
    Returns:
      S_list (list[(d,d)]), b_list (list[(d,)]), N_list (list[int]),
      theta0 (nu,d) warm-start, S_pool (d,d), b_pool (d,)
    """
    dv = _dv(device)
    assert dv.type == "cuda", "GPU required; set device='cuda' and ensure CUDA is available."

    nu = len(sampled)
    first_u = next(i for i in range(nu) if len(sampled[i]) > 0)
    d = sampled[first_u][0][0].numel()

    I = torch.eye(d, device=dv, dtype=torch.float32)
    S_list: list[torch.Tensor] = []
    b_list: list[torch.Tensor] = []
    N_list: list[int] = []
    theta0 = torch.zeros((nu, d), device=dv, dtype=torch.float32)

    S_pool = lam * I.clone()
    b_pool = torch.zeros(d, device=dv, dtype=torch.float32)

    for u, pairs in enumerate(sampled):
        if pairs:
            Z = torch.stack([z.to(dv, non_blocking=True).to(torch.float32) for (z, _) in pairs], 0)  # (n_u,d)
            r = torch.tensor([float(y) for (_, y) in pairs], device=dv, dtype=torch.float32)        # (n_u,)
            S_u = lam * I + Z.transpose(0, 1) @ Z                                                   # (d,d)
            b_u = Z.transpose(0, 1) @ r                                                             # (d,)
            n_u = Z.size(0)
        else:
            S_u = lam * I.clone()
            b_u = torch.zeros(d, device=dv, dtype=torch.float32)
            n_u = 0

        theta0[u] = torch.linalg.solve(S_u, b_u)
        S_list.append(S_u)
        b_list.append(b_u)
        N_list.append(n_u)

        # accumulate pooled stats: S_pool = lam*I + Σ (S_u - lam*I) = Σ Z^T Z + lam*I
        S_pool = S_pool + (S_u - lam * I)
        b_pool = b_pool + b_u

    return S_list, b_list, N_list, theta0, S_pool, b_pool


# ======================================================================
# Baseline (pooled offline): single θ for everyone
# ======================================================================
@torch.no_grad()
def run_off_baseline_adapter(
    *, sampled: List[List[Pair]], test_user: int, lam: float = 1e-3, device: str | torch.device = "cuda"
):
    S_list, b_list, N_list, theta0, S_pool, b_pool = _build_ridge_stats_torch(sampled, lam, device)
    theta = torch.linalg.solve(S_pool, b_pool)  # (d,)
    return {"aggregated": {u: {"theta": theta} for u in range(len(sampled))}}


# ======================================================================
# LinUCB (pooled/global): same closed-form θ as Baseline in offline ridge
# ======================================================================
@torch.no_grad()
def run_off_linucb_pooled_adapter(
    *, sampled: List[List[Pair]], test_user: int, lam: float = 1e-3, device: str | torch.device = "cuda"
):
    return run_off_baseline_adapter(sampled=sampled, test_user=test_user, lam=lam, device=device)


# ======================================================================
# LinUCB-IND (per-user): separate θ_u for each user
# ======================================================================
@torch.no_grad()
def run_off_linucb_ind_adapter(
    *, sampled: List[List[Pair]], test_user: int, lam: float = 1e-3, device: str | torch.device = "cuda"
):
    S_list, b_list, N_list, theta0, S_pool, b_pool = _build_ridge_stats_torch(sampled, lam, device)
    thetas = [torch.linalg.solve(S_list[u], b_list[u]) for u in range(len(sampled))]
    return {"aggregated": {u: {"theta": thetas[u]} for u in range(len(sampled))}}


# ======================================================================
# LinUCB-Neighbor (per-user + neighbor aggregation via top-K cosine)
#   S_i^N = lam*I + Σ_{v∈{i}∪Nbr(i)} (S_v - lam*I)
#   b_i^N = Σ_{v∈{i}∪Nbr(i)} b_v
# ======================================================================
@torch.no_grad()

@torch.no_grad()
def run_off_linucb_neighbor_adapter(
    *,
    sampled: list[list[tuple[torch.Tensor, int]]],
    test_user: int,
    lam: float = 1e-3,
    alpha: float = 1.0,          # <-- now accepted; used as neighbor weight
    delta: float = 0.1,          # <-- accepted for API compat (unused here)
    C1: float = 1.0,             # <-- accepted for API compat (unused here)
    neighbor_k: int = 10,
    device: str | torch.device = "cuda",
):
    """
    GPU closed-form offline 'neighbor' baseline:
      1) build per-user ridge stats on GPU
      2) warm-start θ_u
      3) cosine top-K neighbors on θ
      4) aggregate stats per user with neighbor weight 'alpha':
            S_i^N = lam*I + (S_i - lam*I) + alpha * Σ_{v∈Nbr(i)} (S_v - lam*I)
            b_i^N = b_i + alpha * Σ_{v∈Nbr(i)} b_v
      5) θ_i = solve(S_i^N, b_i^N)
    """
    dv = torch.device(device if isinstance(device, str) else device)
    # --- build ridge stats on GPU
    S_list, b_list, N_list, theta0, S_pool, b_pool = _build_ridge_stats_torch(sampled, lam, dv)
    nu, d = theta0.size(0), theta0.size(1)
    I = torch.eye(d, device=dv, dtype=torch.float32)

    # cosine neighbors on normalized θ
    th = theta0 / (theta0.norm(dim=1, keepdim=True).clamp_min(1e-12))
    sim = th @ th.t()                                # (nu, nu)
    _, order = torch.sort(sim, dim=1, descending=True)

    agg_theta: list[torch.Tensor] = []
    for i in range(nu):
        neigh = order[i]
        neigh = neigh[neigh != i][:neighbor_k]       # drop self, keep top-K

        # aggregate with neighbor weight alpha
        S_sum = S_list[i] - lam * I
        b_sum = b_list[i].clone()
        if neigh.numel() > 0 and alpha != 0.0:
            for v in neigh.tolist():
                S_sum = S_sum + alpha * (S_list[v] - lam * I)
                b_sum = b_sum + alpha * b_list[v]

        S_nei = lam * I + S_sum
        theta_i = torch.linalg.solve(S_nei, b_sum)
        agg_theta.append(theta_i)

    return {"aggregated": {u: {"theta": agg_theta[u]} for u in range(nu)}}
