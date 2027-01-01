"""EMMI edge compression for NuScenes-QA, shared by the MCAN and GPT-2 servers."""

import torch

FEAT_DIM, BOX_DIM = 512, 7


@torch.no_grad()
def _pca_fit(build, present, train, d, chunk):
    """Mean and top-d principal directions of the per-object vectors build(scenes)[present], train scenes only."""
    n, s1, s2 = 0, 0, 0
    for i in range(0, len(train), chunk):
        sl = train[i:i + chunk]
        x = build(sl)[present[sl]].double()
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    mu = s1 / n
    evals, evecs = torch.linalg.eigh(s2 / n - torch.outer(mu, mu))
    W = evecs[:, -d:].flip(1).T.float()                                 # [d, D], top-d directions
    return mu.float(), W, evals[-d:].sum().item() / evals.sum().item()


def _codec(build, present, train, d, chunk):
    mu, W, var = _pca_fit(build, present, train, d, chunk)
    # edge: d fp16 coefficients go over the link; server: decode
    roundtrip = lambda sl: ((((build(sl) - mu) @ W.T).half().float()) @ W + mu) * present[sl].unsqueeze(-1)
    return roundtrip, W, var


def _box_stats(boxes, present, train):
    b = boxes[train][present[train]]
    return b.mean(0), b.std(0).clamp_min(1e-6)


def _report(present, d, var, full_dim, **extra):
    n_obj = present.sum(1).float().mean().item()
    return {"d": d, "var_explained": round(var, 4), "mean_objects": round(n_obj, 1),
            "payload_bytes": round(n_obj * d * 2 + 1),                  # fp16 coeffs + count
            "full_bytes": round(n_obj * full_dim * 2 + 1), **extra}


@torch.no_grad()
def pca_roundtrip(feats, boxes, train_scenes, d, chunk=1000):
    """Edge: [feature; standardized box] (519-d) per detected object -> d PCA coefficients, sent as fp16.
    Server: decode back to feature + box, in place. Mean, components and box statistics come from train
    scenes only; empty slots stay all-zero, so the servers' object masks are unchanged."""
    present = feats.abs().sum(-1) > 0
    train = torch.unique(train_scenes)
    box_mu, box_sd = _box_stats(boxes, present, train)
    build = lambda sl: torch.cat([feats[sl].float(), (boxes[sl] - box_mu) / box_sd], -1)   # [n, N_OBJ, 519]
    roundtrip, _, var = _codec(build, present, train, d, chunk)
    for i in range(0, len(feats), chunk):
        sl = slice(i, i + chunk)
        x = roundtrip(sl)
        feats[sl] = x[..., :FEAT_DIM].to(feats.dtype)
        boxes[sl] = (x[..., FEAT_DIM:] * box_sd + box_mu) * present[sl].unsqueeze(-1)
    return _report(present, d, var, FEAT_DIM + BOX_DIM)


@torch.no_grad()
def fused_pca_roundtrip(feats, cam, boxes, train_scenes, d, mode, chunk=1000):
    """Two edge modalities per object: LiDAR [feature; standardized box] and the camera crop's CLIP feature.
    mode="separate": each modality compressed on its own, d/2 coefficients each.
    mode="joint": EMMI's fuse-then-compress: one PCA on [LiDAR feature; camera feature (rescaled to the LiDAR
    feature's total variance, so neither dominates by scale); box], d coefficients; the data decides how many
    go to each modality. Same payload either way. In place; train scenes only for every statistic."""
    present = feats.abs().sum(-1) > 0
    train = torch.unique(train_scenes)
    box_mu, box_sd = _box_stats(boxes, present, train)
    lidar = lambda sl: torch.cat([feats[sl].float(), (boxes[sl] - box_mu) / box_sd], -1)

    def write(sl, xl, xc):
        feats[sl] = xl[..., :FEAT_DIM].to(feats.dtype)
        boxes[sl] = (xl[..., FEAT_DIM:] * box_sd + box_mu) * present[sl].unsqueeze(-1)
        cam[sl] = xc.to(cam.dtype)

    if mode == "separate":
        assert d % 2 == 0
        rt_l, _, var_l = _codec(lidar, present, train, d // 2, chunk)
        rt_c, _, var_c = _codec(lambda sl: cam[sl].float(), present, train, d // 2, chunk)
        for i in range(0, len(feats), chunk):
            sl = slice(i, i + chunk)
            write(sl, rt_l(sl), rt_c(sl))
        return _report(present, d, (var_l + var_c) / 2, 2 * FEAT_DIM + BOX_DIM, mode=mode,
                       var_explained_lidar=round(var_l, 4), var_explained_camera=round(var_c, 4))

    assert mode == "joint"
    tv = lambda x: sum(x(train[i:i + chunk])[present[train[i:i + chunk]]].double().var(0).sum().item()
                       for i in range(0, len(train), chunk))                # summed over chunks: only the ratio is used
    scale = (tv(lambda sl: feats[sl].float()) / tv(lambda sl: cam[sl].float())) ** 0.5
    build = lambda sl: torch.cat([feats[sl].float(), cam[sl].float() * scale, (boxes[sl] - box_mu) / box_sd], -1)
    roundtrip, W, var = _codec(build, present, train, d, chunk)
    for i in range(0, len(feats), chunk):
        sl = slice(i, i + chunk)
        x = roundtrip(sl)
        write(sl, torch.cat([x[..., :FEAT_DIM], x[..., 2 * FEAT_DIM:]], -1), x[..., FEAT_DIM:2 * FEAT_DIM] / scale)
    dims_cam = (W[:, FEAT_DIM:2 * FEAT_DIM] ** 2).sum().item()          # share of the d directions spent on camera
    return _report(present, d, var, 2 * FEAT_DIM + BOX_DIM, mode=mode, camera_scale=round(scale, 4),
                   dims_on_camera=round(dims_cam, 2), dims_on_lidar=round(d - dims_cam, 2))
