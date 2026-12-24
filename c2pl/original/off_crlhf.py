"""GPU‑first rewrite of Off‑CRLHF (Alg‑1) and Off‑CRLHF2 (Alg‑2).
All heavy linear algebra lives in **torch** — nothing falls back to CPU.
"""
from __future__ import annotations
import numpy as np
import torch, math
from typing import Callable, Dict, List, Sequence, Tuple
################################################################################
# helpers
################################################################################

def _max_znorm_for_user(data):
    # data: Sequence[(z, y)] with z as torch.Tensor
    with torch.no_grad():
        if len(data) == 0:
            return 0.0
        Z = torch.stack([r[0] for r in data])
        return float(Z.norm(dim=1).max().cpu().item())

def _max_znorm_all_users(datasets):
    m = 0.0
    for data in datasets:
        m = max(m, _max_znorm_for_user(data))
    return m


# --- Telemetry helpers --------------------------------------------------------
def _graph_stats(G: dict[int, list[int]]):
    U = len(G)
    deg = [len(G[u]) for u in G]
    m_edges = sum(deg) // 2                    # undirected edges
    avg_deg = (2.0 * m_edges / U) if U else 0.0

    # connected components
    seen, comp_sizes = set(), []
    for u in G:
        if u in seen: 
            continue
        stack, size = [u], 0
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v); size += 1
            for w in G[v]:
                if w not in seen:
                    stack.append(w)
        comp_sizes.append(size)

    n_comp = len(comp_sizes)
    largest = max(comp_sizes) if comp_sizes else 0
    return m_edges, avg_deg, n_comp, largest




def sigmoid(x: torch.Tensor) -> torch.Tensor:      # torch already has one
    return torch.sigmoid(x)

################################################################################
# GPU logistic‑MLE (shared)
################################################################################

def mle_logistic_regression(Z: torch.Tensor, Y: torch.Tensor, lam: float, max_iter=100) -> torch.Tensor:
    """Torch L‑BFGS MLE with ℓ2 reg; Z,Y already on *same* device."""
    d = Z.size(1)
    θ = torch.zeros(d, device=Z.device, requires_grad=True)
    opt = torch.optim.LBFGS([θ], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.softplus(-Z@θ)*Y + torch.nn.functional.softplus(Z@θ)*(1-Y)
        obj  = loss.sum() + .5*lam*(θ@θ)
        obj.backward(); return obj
    opt.step(closure)
    return θ.detach()

################################################################################
# information matrix  (λ/κ I + Σ z zᵀ)
################################################################################

def info_matrix(Z: torch.Tensor, lam: float, kappa: float) -> torch.Tensor:
    d = Z.size(1)
    return (lam/kappa)*torch.eye(d, device=Z.device) + Z.T @ Z

################################################################################
# θ̂, CI, M  (variant‑specific)
################################################################################


def beta_tilde_crlhf2(N,d,*,lam,kappa,U,delta):
    logterm = 2*math.log(2*U/delta)
    return (   math.sqrt(d*math.log1p(4*kappa*N/(lam*d)) + logterm) + math.sqrt(lam*kappa)) / kappa

def pick_gamma_hat(theta_stack, CIs, alpha=1.0, k_star=None, delta_trim=0.0):
    """
    theta_stack: torch.Tensor with shape [U, d]  (offline θ̂_u for all users)
    CIs:         list/np.array length U          (CI_u for each user)
    alpha:       edge test multiplier
    k_star:      target average degree; default ≈ ceil(log U)
    delta_trim:  optional, drop top 'delta_trim' fraction of largest margins when
                 computing final gamma (usually 0.0)
    returns:     gamma_hat (float), T (float) and a function edge_ok(i,j)->bool
    """
    U = theta_stack.shape[0]
    if k_star is None:
        k_star = max(6, int(np.ceil(np.log(max(U, 3)))))  # simple default

    # 1) pairwise L2 distances D[i,j] = ||θ_i - θ_j||_2
    with torch.no_grad():
        D = torch.cdist(theta_stack, theta_stack, p=2).cpu().numpy()  # [U,U]

    # 2) CI buffer matrix A[i,j] = α (CI_i + CI_j)
    CIs = np.asarray(CIs, dtype=float)
    A = alpha * (CIs[:, None] + CIs[None, :])                          # [U,U]

    # 3) Margin-adjusted distances m_ij = ||θ_i-θ_j|| - α (CI_i+CI_j)
    M = D - A
    np.fill_diagonal(M, np.inf)  # never self-connect during threshold search

    # 4) Binary search a threshold T so avg degree ≈ k_star
    M_ut = M[np.triu_indices(U, 1)]  # only need bounds for search
    lo, hi = float(np.min(M_ut)), float(np.max(M_ut))

    def avg_degree_for(T):
        E = (M <= T).astype(np.uint8)   # symmetric by construction
        # make sure diagonal isn't counted
        np.fill_diagonal(E, 0)
        return E.sum() / U  # sum counts both directions, which equals avg degree * U

    for _ in range(25):  # enough for ~1e-7 relative precision on typical scales
        mid = 0.5 * (lo + hi)
        deg = avg_degree_for(mid)
        if deg < k_star:
            hi = mid
        else:
            lo = mid
    T = 0.5 * (lo + hi)

    # 5) Recover a single gamma_hat if your downstream expects a scalar.
    #    We add back a "typical" CI buffer; using median is robust.
    #    Optionally trim extreme selected margins before taking the median.
    #    Collect margins of edges selected at T:
    E = (M <= T)
    np.fill_diagonal(E, False)
    sel_margins = M[E]
    if delta_trim > 0 and sel_margins.size:
        q = np.quantile(sel_margins, 1 - delta_trim)
        sel_margins = sel_margins[sel_margins <= q]
    typical_margin = float(np.median(sel_margins)) if sel_margins.size else T
    typical_CI = float(np.median(CIs)) if CIs.size else 0.0
    gamma_hat = typical_margin + alpha * (3 * typical_CI)

    # If you want per-pair thresholds instead of a single scalar gamma:
    def edge_ok(i, j):
        return (D[i, j] <= T + alpha * (CIs[i] + CIs[j]))

    return gamma_hat, T, edge_ok

def stats_off_crlhf2(
    Z: torch.Tensor, Y: torch.Tensor, *, lam: float, kappa: float, delta: float, U: int
    ) -> Tuple[torch.Tensor, float, torch.Tensor]:
    θ̂ = mle_logistic_regression(Z, Y, lam)
    M  = info_matrix(Z, lam, kappa)
    d, N = Z.size(1), len(Y)

    λmin = torch.linalg.eigvalsh(M).min().clamp_min(1e-12).item()
    logterm = 2*math.log(2*U/delta)
    ci_num  = math.sqrt(lam*kappa) + 2*math.sqrt(d*math.log1p(4*kappa*N/(lam*d)) + logterm)
    CI      = ci_num / (kappa * math.sqrt(λmin))
    return θ̂, CI, M


################################################################################
# Graph utils (CPU, negligible cost)
################################################################################

def build_similarity_graph(thetas: List[torch.Tensor], cis: List[float], gamma_hat: float, alpha: float = 1.0) -> Dict[int, List[int]]:   
    G={u:[] for u in range(len(thetas))}
    for i in range(len(thetas)):
        for j in range(i+1,len(thetas)):
            if torch.norm(thetas[i]-thetas[j]).item() < gamma_hat - alpha*(cis[i]+cis[j]):
                G[i].append(j); G[j].append(i)
    return G

################################################################################
# Aggregation (GPU)
################################################################################

def aggregate_user(u:int,G:Dict[int,List[int]],datasets,*,lam,kappa,device):
    members=[u]+G[u]
    pooled=[item for m in members for item in datasets[m]]
    Z=torch.stack([row[0] for row in pooled]).to(device)
    Y=torch.tensor([row[1] for row in pooled], device=device, dtype=torch.float32)
    tht = mle_logistic_regression(Z,Y,lam)
    Mt = info_matrix(Z,lam,kappa)
    return tht,Mt,len(Y)

################################################################################
# Pessimistic value helpers (GPU straight‑through)
################################################################################

def beta_tilde(N:int,d:int,*,lam,kappa,U,delta):
    return (2*math.sqrt(d*math.log1p(4*kappa*N/(lam*d))+2*math.log(2*U/delta)) + math.sqrt(lam*kappa))/kappa

################################################################################
# Generic runner (torch everywhere)
################################################################################

def _run_generic_gpu(
        datasets: List[Sequence[Tuple[torch.Tensor,int]]],
        test_user:int,
        *,
        kappa:float, lam:float, delta:float,
        gamma_hat:float, alpha:float,
        w: torch.Tensor|None,
        stats_fn: Callable[...,Tuple[torch.Tensor,float,torch.Tensor]],
        stats_kwargs: dict,
        device:str|torch.device="cuda",
    ):

    dv=torch.device(device if torch.cuda.is_available() else "cpu")
    U=len(datasets); d=datasets[0][0][0].size(0)
    w=torch.zeros(d,device=dv) if w is None else w.to(dv)

    # --- κ sanity: make sure κ ≥ max ||z|| or scale your features
    max_z = _max_znorm_all_users(datasets)

    kappa_eff = max(kappa, max_z)

    # Option B (snap up to nearest 0.1 if you prefer “round up” behavior)
    # kappa_eff = max(kappa, float(math.ceil(max_z * 10.0) / 10.0))

    # if kappa_eff > kappa + 1e-12:
    #     print(f"[Off-CRLHF] Adjusting kappa from {kappa} -> {kappa_eff:.3f} (max||z||={max_z:.3f})")
    # kappa = kappa_eff

    thh, CIs, Ms = [], [], []
    # delta_u = delta/(2*U)
    delta_u = delta
    for u, data in enumerate(datasets):
        Z=torch.stack([r[0] for r in data]).to(dv)
        Y=torch.tensor([r[1] for r in data],dtype=torch.float32,device=dv)

        th, ci, M = stats_fn(Z, Y, lam=lam, kappa=kappa, delta=delta, U=U, **stats_kwargs)


        thh.append(th); CIs.append(ci); Ms.append(M)

    

    # ---------- build theta_stack and basic telemetry stats ----------
    theta_stack = torch.stack(thh, dim=0).to(dv)     # [U, d]

    # pairwise distances (for telemetry only; not required if you use pick_gamma_hat)
    with torch.no_grad():
        D = torch.cdist(theta_stack, theta_stack, p=2).cpu().numpy()  # [U,U]
    D_ut   = D[np.triu_indices(U, 1)]
    typical = float(np.median(D_ut)) if D_ut.size else 0.0
    q60     = float(np.quantile(D_ut, 0.60)) if D_ut.size else 0.0
    med_CI  = float(np.median(np.array(CIs))) if len(CIs) else 0.0
    gh_user = gamma_hat
    if gamma_hat == "auto":
        # ---------- choose gamma_hat (use target-degree picker if 'auto'/nonpositive) ----------
        if (isinstance(gamma_hat, str) and gamma_hat.lower() == "auto") or \
        (isinstance(gamma_hat, (int, float)) and gamma_hat <= 0):
            # grab the adaptive threshold
            gamma_hat, T, edge_ok = pick_gamma_hat(theta_stack, CIs, alpha=alpha, k_star=None, delta_trim=0.0)
            # If you want to keep per-edge thresholds later you can store T/edge_ok
        # else: keep the user-specified gamma_hat


        # # --- choose gamma_hat adaptively if it's too small (or if user passes "auto")
        # import numpy as np
        # theta_stack = torch.stack(thh)               # (U, d)
        # with torch.no_grad():
        #     # pairwise distances (upper triangle)
        #     D = torch.cdist(theta_stack, theta_stack).cpu().numpy()
        #     # exclude zeros on diagonal
        #     D_ut = D[np.triu_indices(U, k=1)]
        #     typical = float(np.median(D_ut)) if D_ut.size else 0.0
        #     q60     = float(np.quantile(D_ut, 0.60)) if D_ut.size else 0.0
        #     med_CI  = float(np.median(np.array(CIs))) if CIs else 0.0
        #     # Required margin from the edge test: need gamma_hat > distance + α*(CI_i+CI_j)
        #     # Using median pair: distance≈typical and CI_i+CI_j≈2*med_CI
        #     needed_for_median = typical + alpha * (1.8 * med_CI)
        #     # A bit more permissive: aim between median and 60th percentile distance
        #     candidate = max(needed_for_median, q60 + alpha * (1.8 * med_CI))
        # # If the provided gamma_hat is None, "auto", <=0, or just too small, bump it.
        # gh_user = gamma_hat
        # if (isinstance(gamma_hat, str) and gamma_hat.lower() == "auto") or (isinstance(gamma_hat, (int, float)) and gamma_hat <= 0):
        #     gamma_hat = candidate
        # elif isinstance(gamma_hat, (int, float)) and gamma_hat < candidate:
        #     # make it just large enough to connect typical pairs, plus a tiny epsilon
        #     gamma_hat = candidate + 1e-6

        # # optional: reduce alpha if you still see sparse graphs
        # # alpha = min(alpha, 0.5)
        gamma_hat -= 5
        # # alpha = 1e-3
    G = build_similarity_graph(thh, CIs, gamma_hat, alpha)
    

    # after G=build_similarity_graph(...)
    edges, avg_deg, n_comp, largest = _graph_stats(G)

    print(f"[Off-CRLHF] U={U} edges={edges} avg_deg={avg_deg:.2f} "
        f"components={n_comp} largest_comp={largest} "
        f"median_CI={med_CI:.4f} typical_dθ={typical:.4f} q60_dθ={q60:.4f} "
        f"gamma_hat={gamma_hat:.4f} (user={gh_user})")

    agg={}
    for u in range(U):
        tht,Mt,Nt=aggregate_user(u,G,datasets,lam=lam,kappa=kappa,device=dv)
        agg[u]={"theta":tht,"M":Mt,"N":Nt}

    info=agg[test_user]
    # beta=beta_tilde(info["N"],d,lam=lam,kappa=kappa,U=U,delta=delta)
    beta = beta_tilde_crlhf2(info["N"], d, lam=lam, kappa=kappa, U=U, delta=delta)
    def J_tilde(phi_bar:torch.Tensor)->torch.Tensor:
        diff=phi_bar.to(dv)-w
        L = torch.linalg.cholesky(info["M"])
        quad = torch.linalg.solve_triangular(L, diff, upper=False)
        # quad = torch.linalg.vector_norm(quad) # commented this

        # quad=torch.sqrt((diff @ torch.linalg.inv(info["M"]) @ diff).clamp(min=1e-12))
        return diff @ info["theta"] - beta*quad

    return {
        "telemetry": {
            "edges": edges,
            "avg_degree": avg_deg,
            "components": n_comp,
            "largest_component": largest,
            "median_CI": med_CI,
            "gamma_hat_used": gamma_hat,
            "deg_test": len(G.get(test_user, [])),   # <--- add this line
        },
        "graph":G,
        "theta_hat":thh,
        "CI":CIs,
        "aggregated":agg,
        "J_tilde":J_tilde,
        "beta_tilde":beta,
    }

################################################################################
# Torch KMEANS
################################################################################
def kmeans_torch(X: torch.Tensor, k: int, n_iter: int = 20) -> torch.Tensor:
    # X: (n, d) on CUDA
    n, d = X.shape
    # Random init
    centroids = X[torch.randperm(n)[:k]]
    for _ in range(n_iter):
        dist = torch.cdist(X, centroids)  # (n, k)
        labels = dist.argmin(dim=1)
        # Update centroids
        for i in range(k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                centroids[i] = cluster_points.mean(dim=0)
    return labels

def _run_kmeans_gpu(
        datasets: List[Sequence[Tuple[torch.Tensor,int]]],
        test_user:int,
        *,
        kappa:float, lam:float, delta:float = 0.05,
        num_clusters: int,
        w: torch.Tensor|None = None,
        stats_fn: Callable[...,Tuple[torch.Tensor,float,torch.Tensor]] = stats_off_crlhf2,
        stats_kwargs: dict,
        device:str|torch.device="cuda",
    ):
    dv=torch.device(device if torch.cuda.is_available() else "cpu")
    U=len(datasets); d=datasets[0][0][0].size(0)
    w=torch.zeros(d,device=dv) if w is None else w.to(dv)

    # Step 1: Estimate θ̂_u for each user
    thh, CIs, Ms = [], [], []
    delta_u = delta/(2*U)
    for u, data in enumerate(datasets):
        Z=torch.stack([r[0] for r in data]).to(dv)
        Y=torch.tensor([r[1] for r in data],dtype=torch.float32,device=dv)
        # th, ci, M = stats_fn(Z,Y,lam=lam,kappa=kappa,delta_user=delta_u,U=U,**stats_kwargs)
        

        th, ci, M = stats_fn(
            Z, Y,
            lam=lam, kappa=kappa,
            delta=delta, U=U,
            **stats_kwargs
        )
        thh.append(th); CIs.append(ci); Ms.append(M)

    # Step 2: Run KMeans on θ̂_u's (on CPU, since sklearn doesn't support torch tensors)
    X_th = torch.stack(thh).to(dv)
    cluster_labels = kmeans_torch(X_th, k=num_clusters)


    # Step 3: Aggregate data from users in the same cluster
    agg = {}
    for u in range(U):
        u_cluster = cluster_labels[u]
        cluster_users = [v for v in range(U) if cluster_labels[v] == u_cluster]

        # Aggregate Z, Y from cluster users
        Z_all, Y_all = [], []
        for v in cluster_users:
            for z, y in datasets[v]:
                Z_all.append(z); Y_all.append(y)

        Z_tensor = torch.stack(Z_all).to(dv)
        Y_tensor = torch.tensor(Y_all, dtype=torch.float32, device=dv)

        # Recompute θ̃_u using the aggregated data
        th_agg, _, M_agg = stats_fn(Z_tensor, Y_tensor, lam=lam, kappa=kappa, delta=delta_u, U=U, **stats_kwargs)
        agg[u] = {"theta": th_agg, "M": M_agg, "N": len(Y_all)}

    # Step 4: Compute β̃ and pessimistic value estimate
    info = agg[test_user]
    beta = beta_tilde(info["N"], d, lam=lam, kappa=kappa, U=U, delta=delta)

    def J_tilde(phi_bar:torch.Tensor)->torch.Tensor:
        diff = phi_bar.to(dv) - w
        L = torch.linalg.cholesky(info["M"])
        quad = torch.linalg.solve_triangular(L, diff, upper=False)
        quad = torch.linalg.vector_norm(quad)

        # quad = torch.sqrt((diff @ torch.linalg.inv(info["M"]) @ diff).clamp(min=1e-12))
        return diff @ info["theta"] - beta * quad

    return {
        "cluster_labels": cluster_labels,
        "theta_hat": thh,
        "CI": CIs,
        "aggregated": agg,
        "J_tilde": J_tilde,
        "beta_tilde": beta,
    }

################################################################################
# Public wrappers (GPU)
################################################################################

def run_off_crlhf_gpu(*, test_user:int, datasets, kappa:float, lam:float=1.0, delta:float=.05, gamma_hat:float=.1, alpha:float=1.0, w=None, device="cuda"):
    return _run_generic_gpu(datasets,test_user,kappa=kappa,lam=lam,delta=delta,
                            gamma_hat=gamma_hat,alpha=alpha,w=w,
                            stats_fn=stats_off_crlhf,stats_kwargs={},device=device)


# def run_off_crlhf2_gpu(*, test_user:int, datasets, kappa:float, lambda_a:float, lam:float=1.0, delta:float=.05, gamma_hat:float=.1, alpha:float=1.0, w=None, device="cuda"):
#     # return _run_generic_gpu(datasets,test_user,kappa=kappa,lam=lam, lambda_a = lambda_a , delta=delta,
#     #                         gamma_hat=gamma_hat,alpha=alpha,w=w,
#     #                         stats_fn=stats_off_crlhf2,stats_kwargs={"lambda_a":lambda_a},device=device)
#     return _run_generic_gpu(
#         datasets, test_user,
#         kappa=kappa, lam=lam, delta=delta,
#         gamma_hat=gamma_hat, alpha=alpha, w=w,
#         stats_fn=stats_off_crlhf2,
#         stats_kwargs={"lambda_a": lambda_a},   # ✅ only here
#         device=device,
#     )

def run_off_crlhf2_gpu(*, test_user, datasets, kappa, lam=1.0, delta=0.05,
                       gamma_hat="auto", alpha=1.0, w=None, device="cuda"):
    return _run_generic_gpu(
        datasets, test_user,
        kappa=kappa, lam=lam, delta=delta,
        gamma_hat=gamma_hat, alpha=alpha, w=w,
        stats_fn=stats_off_crlhf2, stats_kwargs={},
        device=device
    )

################################################################################
# smoke test
################################################################################
if __name__ == "__main__":
    torch.manual_seed(0)
    U,d=4,6
    true_t=[torch.randn(d)/d**.5 for _ in range(U)]
    def synth(θ,N=120):
        Z=torch.randn(N,d)
        Y=(torch.rand(N)<torch.sigmoid(Z@θ)).float()
        return [(Z[i],int(Y[i].item())) for i in range(N)]
    data=[synth(t) for t in true_t]
    res=run_off_crlhf_gpu(test_user=0,datasets=data,kappa=.5)
    print("β̃=",res["beta_tilde"])
