"""EMMI edge compression for NuScenes-QA, shared by the MCAN and GPT-2 servers."""

import torch

FEAT_DIM, BOX_DIM = 512, 7


@torch.no_grad()
def pca_roundtrip(feats, boxes, train_scenes, d, chunk=1000):
    """Edge: [feature; standardized box] (519-d) per detected object -> d PCA coefficients, sent as fp16.
    Server: decode back to feature + box, in place. Mean, components and box statistics come from train
    scenes only; empty slots stay all-zero, so the servers' object masks are unchanged."""
    present = feats.abs().sum(-1) > 0
    train = torch.unique(train_scenes)
    b = boxes[train][present[train]]
    box_mu, box_sd = b.mean(0), b.std(0).clamp_min(1e-6)
    obj = lambda sl: torch.cat([feats[sl].float(), (boxes[sl] - box_mu) / box_sd], -1)   # [n, N_OBJ, 519]
    n, s1, s2 = 0, torch.zeros(FEAT_DIM + BOX_DIM, dtype=torch.float64, device=feats.device), 0
    for i in range(0, len(train), chunk):
        sl = train[i:i + chunk]
        x = obj(sl)[present[sl]].double()
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    mu = s1 / n
    evals, evecs = torch.linalg.eigh(s2 / n - torch.outer(mu, mu))
    W = evecs[:, -d:].flip(1).T.float()                                 # [d, 519], top-d directions
    mu = mu.float()
    for i in range(0, len(feats), chunk):
        sl = slice(i, i + chunk)
        z = ((obj(sl) - mu) @ W.T).half().float()                        # what goes over the link
        x = (z @ W + mu) * present[sl].unsqueeze(-1)
        feats[sl] = x[..., :FEAT_DIM].to(feats.dtype)
        boxes[sl] = (x[..., FEAT_DIM:] * box_sd + box_mu) * present[sl].unsqueeze(-1)
    n_obj = present.sum(1).float().mean().item()
    return {"d": d, "var_explained": round(evals[-d:].sum().item() / evals.sum().item(), 4),
            "mean_objects": round(n_obj, 1), "payload_bytes": round(n_obj * d * 2 + 1),   # fp16 coeffs + count
            "full_bytes": round(n_obj * (FEAT_DIM + BOX_DIM) * 2 + 1)}
