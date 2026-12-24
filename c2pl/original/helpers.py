import torch

def load_synthetic_pairwise(
    dataset_name: str | None,
    *,
    device,
    n_users: int = 40,
    d: int = 768,
    pairs_per_user: int = 1500,    # keep >1000 so your MIN_KEEP filter passes
    beta: float = 5.0,             # BTL temperature (higher = less noise)
    seed: int = 32,
    # --- clustering knobs ---
    n_clusters: int | None = 4,    # if None ⇒ old behavior (each user its own θ★)
    cluster_sizes: list[int] | None = None,  # explicit sizes that sum to n_users
    # --- per-user noise within a cluster ---
    noise: bool = False,           # if True, make θ★_user = θ★_cluster + ε_user
    noise_scale: float = 3e-2,     # std of ε_user ~ N(0, noise_scale^2 I_d)
    # --- NEW: per-user sample counts ---
    sample_size_list: list[int] | None = None,
    ):
    """
    Returns (combined, meta) with the SAME structure as your reddit loader:

      combined[u] = (emb, pref)
        emb  : (N_u, 2, d) float32 on `device`
        pref : (N_u,) int64         on `device`   (1 ⇒ item-0 (FIRST) wins)

      meta = {
        "theta_true": {user_id: theta_u (d,) tensor on `device`},
        "d": d,
        "beta": beta,
        # clustering info:
        "cluster_id": {user_id: int cluster index},
        "theta_cluster": {cluster_index: theta_c tensor},
        "n_clusters": C,
        "cluster_sizes": sizes,
        "noise": noise,
        "noise_scale": noise_scale,
        # NEW:
        "n_samples_per_user": {user_id: N_u},
        "sample_size_list_input": sample_size_list,  # None or the provided list
      }

    Behavior:
      - If `sample_size_list is None`, every user gets exactly `pairs_per_user` samples.
      - If `sample_size_list` is provided, it must be a list of length `n_users`;
        user u receives `sample_size_list[u]` samples.
      - Clustering is unaffected by `sample_size_list`.
    """
    # RNGs
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    gen_cpu = torch.Generator(); gen_cpu.manual_seed(seed + 12345)  # for randperm/CPU ops

    # ---------- per-user sample sizes ----------
    if sample_size_list is None:
        per_user_N = [int(pairs_per_user)] * n_users
    else:
        assert isinstance(sample_size_list, (list, tuple)), "sample_size_list must be a list/tuple of ints."
        assert len(sample_size_list) == n_users, "sample_size_list must have length equal to n_users."
        per_user_N = [int(max(0, n)) for n in sample_size_list]  # allow zeros; clamp negatives to 0

    # ---------- cluster layout ----------
    if cluster_sizes is not None:
        assert isinstance(cluster_sizes, (list, tuple)) and sum(cluster_sizes) == n_users, \
            "cluster_sizes must be a list of positive ints summing to n_users."
        sizes = list(map(int, cluster_sizes))
        C = len(sizes)
        print("C", C)
    else:
        # default: if n_clusters is None, recover old behavior (each user its own θ★)
        C = n_users if n_clusters is None else int(n_clusters)
        assert 1 <= C <= n_users, "n_clusters must be in [1, n_users]"
        base, r = divmod(n_users, C)
        sizes = [base + (1 if i < r else 0) for i in range(C)]

    # random partition of users into clusters (balanced by `sizes`)
    perm = torch.randperm(n_users, generator=gen_cpu).tolist()
    user2cluster = {}
    offset = 0
    for c, sz in enumerate(sizes):
        for uidx in perm[offset:offset + sz]:
            user2cluster[uidx] = c
        offset += sz

    # sample one θ★ per cluster (unit vectors), with separation
    eps = 1e-12
    centers = []
    while len(centers) < C:
        v = torch.randn(d, generator=gen, device=device, dtype=torch.float32)
        v = v / (v.norm() + eps)
        # enforce separation: |cos(angle)| < 0.7  (~> >45°–55° apart)
        if all((v @ c).abs() < 0.7 for c in centers):
            centers.append(v)

    theta_cluster = {c: centers[c] for c in range(C)}

    # ---------- generate per-user data ----------
    combined, theta_true, cluster_id_meta = {}, {}, {}
    n_samples_meta = {}

    for u in range(n_users):
        uid = f"synthetic_user_{u:03d}"
        cid = user2cluster[u]
        N = per_user_N[u]

        # base vector from the cluster
        theta_u = theta_cluster[cid]

        # optional per-user jitter + renormalize
        if noise:
            jitter = torch.randn(d, generator=gen, device=device, dtype=torch.float32) * noise_scale
            theta_u = theta_u + jitter
            theta_u = theta_u / (theta_u.norm() + eps)

        theta_true[uid] = theta_u
        cluster_id_meta[uid] = cid
        n_samples_meta[uid] = N

        if N == 0:
            # still return empty tensors on device with correct shapes
            emb = torch.empty((0, 2, d), device=device, dtype=torch.float32)
            y = torch.empty((0,), device=device, dtype=torch.int64)
            combined[uid] = (emb, y)
            continue

        # Batch-generate features on-device
        phi0 = torch.randn(N, d, generator=gen, device=device, dtype=torch.float32)
        phi1 = torch.randn(N, d, generator=gen, device=device, dtype=torch.float32)

        # Optional normalization (kept commented to preserve previous behavior)
        # n0 = phi0.norm(dim=1, keepdim=True).clamp_min(1.0)
        # n1 = phi1.norm(dim=1, keepdim=True).clamp_min(1.0)
        # phi0 = phi0 / n0
        # phi1 = phi1 / n1

        # Bradley–Terry–Luce probability: y=1 (FIRST item wins)
        score0 = phi0 @ theta_u                          # [N]
        score1 = phi1 @ theta_u                          # [N]
        p = torch.sigmoid(beta * (score0 - score1))      # y=1 ⇒ first wins
        y = torch.bernoulli(p).to(torch.int64)           # [N] in {0,1}

        # Pack emb: emb[i,0]=φ0, emb[i,1]=φ1
        emb = torch.stack((phi0, phi1), dim=1)           # [N, 2, d]
        combined[uid] = (emb, y)

    meta = {
        "theta_true": theta_true,
        "d": d,
        "beta": beta,
        "cluster_id": cluster_id_meta,
        "theta_cluster": theta_cluster,
        "n_clusters": C,
        "cluster_sizes": sizes,
        "noise": noise,
        "noise_scale": noise_scale,
        "n_samples_per_user": n_samples_meta,
        "sample_size_list_input": sample_size_list,
    }
    return combined, meta
