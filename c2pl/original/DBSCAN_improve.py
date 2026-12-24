# DBSCAN_improve_gpu.py
import torch
import numpy as np
from utils import edge_probability, is_power2, isInvertible
from Base import LinUCB_IND

# ------------------------------ Torch DBSCAN ------------------------------
# in DBSCAN_improve.py (GPU version)
import builtins as _bi

class DBSCANTorch:
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = float(eps)
        self.min_samples = min_samples

    @torch.no_grad()
    def fit_predict(self, X):
        # Accept numpy, list, or torch; force torch float32 on GPU if available
        if isinstance(X, torch.Tensor):
            X = X.to(dtype=torch.float32, device=("cuda" if torch.cuda.is_available() else X.device))
        else:
            X = torch.as_tensor(
                np.asarray(X, dtype=np.float32),
                dtype=torch.float32,
                device=("cuda" if torch.cuda.is_available() else "cpu"),
            )

        n = X.shape[0]
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=X.device)

        D = torch.cdist(X, X)             # (n, n)
        nbrs = D <= self.eps

        labels  = -torch.ones(n, dtype=torch.long, device=X.device)
        visited = torch.zeros(n, dtype=torch.bool, device=X.device)
        cluster_id = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            N_i = torch.nonzero(nbrs[i], as_tuple=False).flatten()  # LongTensor
            if N_i.numel() < self.min_samples:
                continue

            labels[i] = cluster_id
            j = 0
            while j < N_i.numel():
                p = N_i[j].item()  # ← Python int without calling int()
                if not bool(visited[p].item()):
                    visited[p] = True
                    N_p = torch.nonzero(nbrs[p], as_tuple=False).flatten()
                    if N_p.numel() >= self.min_samples:
                        N_i = torch.unique(torch.cat([N_i, N_p], dim=0))
                if bool((labels[p] == -1).item()):
                    labels[p] = cluster_id
                j += 1
            cluster_id += 1
        return labels


# ------------------------------ Cluster (torch) ------------------------------
class Cluster:
    def __init__(self, users, S, b, N, device=None, dtype=torch.float32):
        self.users = users
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype

        # allow numpy inputs; store as torch
        self.S = torch.as_tensor(S, device=self.device, dtype=self.dtype)
        self.b = torch.as_tensor(b, device=self.device, dtype=self.dtype)
        self.N = torch.as_tensor(N, device=self.device, dtype=self.dtype)

        self.Sinv = torch.linalg.inv(self.S)
        self.theta = self.Sinv @ self.b

# ------------------------------ OffDBSCAN_improve (GPU) ------------------------------
class OffDBSCAN_improve(LinUCB_IND):
    """
    GPU version (Torch) with same constructor & methods.
    - self.theta: torch.Tensor of shape (nu, d) on self.device
    - self.S, self.b, self.N expected to be set externally (lists/arrays);
      we accept numpy or torch and lift to device when used.
    """
    def __init__(self, nu, d, T, ni, eps, min_samples, C1, device=None, dtype=torch.float32):

        super().__init__(nu, d, T, ni)


        self.eps = float(eps)
        self.min_samples = _bi.int(min_samples)
        self.C1 = C1
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype

        # parameters per user
        self.theta = torch.zeros((nu, d), device=self.device, dtype=self.dtype)

        # slots expected to be filled by caller (lists or arrays)
        self.S = None  # list/array per user, each (d,d)
        self.b = None  # list/array per user, each (d,)
        self.N = None  # list/array per user, each scalar
        self.ucb_lambda = 0.0  # set by caller

    def _ensure_stats_on_device(self):
        """
        Convert S,b,N (which may be lists of numpy arrays) into torch tensors
        on self.device with correct dtype.
        """
        assert self.S is not None and self.b is not None and self.N is not None, \
            "S, b, N must be set before update()."

        nu = self.theta.size(0)
        d = self.theta.size(1)

        S_t = []
        b_t = []
        N_t = []

        for u in range(nu):
            S_u = torch.as_tensor(self.S[u], device=self.device, dtype=self.dtype)
            b_u = torch.as_tensor(self.b[u], device=self.device, dtype=self.dtype)
            N_u = torch.as_tensor(self.N[u], device=self.device, dtype=self.dtype)
            S_t.append(S_u)
            b_t.append(b_u)
            N_t.append(N_u)

        # stack for vectorized ops if needed
        self.S_t = torch.stack(S_t, dim=0)  # (nu, d, d)
        self.b_t = torch.stack(b_t, dim=0)  # (nu, d)
        self.N_t = torch.stack(N_t, dim=0)  # (nu,)

    @torch.no_grad()
    def cluster_theta(self):
        # force torch tensor on the right device/dtype
        self.theta = torch.as_tensor(self.theta, device=self.device, dtype=self.dtype)

        dbscan = DBSCANTorch(eps=self.eps, min_samples=self.min_samples)
        labels = dbscan.fit_predict(self.theta)  # (nu,)
        vals, counts = torch.unique(labels, return_counts=True)
        print({int(v.item()): int(c.item()) for v, c in zip(vals, counts)})

        clusters = {}
        for u in range(labels.numel()):
            lbl = labels[u].item()   # ← no int(...)
            if lbl == -1:
                continue
            clusters.setdefault(lbl, []).append(u)
        return clusters


    @torch.no_grad()
    def collaborative_filtering(self, clusters):
        """
        For each cluster C, compute
           S_C = sum_k (S_k - λ I) + λ I,   b_C = sum_k b_k
           θ_C = S_C^{-1} b_C
        and assign θ_u = θ_C for all u in C.
        """
        nu, d = self.theta.shape
        I = torch.eye(d, device=self.device, dtype=self.dtype)
        lam = torch.as_tensor(self.ucb_lambda, device=self.device, dtype=self.dtype)

        self._ensure_stats_on_device()

        for users in clusters.values():
            idx = torch.as_tensor(users, device=self.device, dtype=torch.long)

            # sum S_k - λI over cluster, then + λI
            cluster_S = (self.S_t[idx] - lam * I).sum(dim=0) + lam * I   # (d,d)
            cluster_b = self.b_t[idx].sum(dim=0)                         # (d,)
            # cluster_N = self.N_t[idx].sum()  # kept for parity; unused below

            cluster_Sinv = torch.linalg.inv(cluster_S)
            cluster_theta = cluster_Sinv @ cluster_b                      # (d,)

            # broadcast to all users in the cluster
            self.theta[idx, :] = cluster_theta

    def update(self):
        clusters = self.cluster_theta()
        self.collaborative_filtering(clusters)
