"""
Baseline B — raw-data offload to a native MLLM (LLaVA-1.5-7B, own vision tower).

The edge sends the original JPEG + caption; the server runs the full LLaVA
model on them.  Scored on exactly the same test pairs as EMMI (same split
window, same caption choice and negatives — see emma/data/coco_raw.py).

Two accuracy numbers:
  - zero-shot   : P("yes") vs P("no") for the next token after the prompt.
                  Reported at margin 0, at a threshold calibrated on a held-out
                  validation subset, and as threshold-free AUC.
  - linear probe: logistic regression on LLaVA's last-layer hidden state at the
                  final prompt token, trained on a train-split subset — the
                  closest analogue to EMMI's trained head on a frozen backbone.
Plus server latency (batch 1, preprocess + prefill) and peak GPU memory.

Usage:
    python3 eval_raw_offload.py --fetch-only      # caches raw test split (login node)
    python3 eval_llava_raw.py --fetch-only        # caches raw train/valid subsets
    python3 eval_llava_raw.py                     # GPU node
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from emma.data.coco_raw import stream_raw_samples, build_pairs, split_offset, decode

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
PROMPT = ("USER: <image>\nCaption: \"{cap}\"\n"
          "Does this caption accurately describe the image? Answer yes or no. ASSISTANT:")

parser = argparse.ArgumentParser()
parser.add_argument("--n-train", type=int, default=72_000)
parser.add_argument("--n-valid", type=int, default=5_000)
parser.add_argument("--n-test",  type=int, default=5_000)
parser.add_argument("--n-probe-train", type=int, default=5_000,
                    help="train-split images for the linear probe (2 pairs each)")
parser.add_argument("--n-calib", type=int, default=500,
                    help="valid-split images for threshold/probe-wd selection")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--n-runs", type=int, default=50)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--fetch-only", action="store_true")
parser.add_argument("--feat-dir", default="results/llava_raw_feats")
parser.add_argument("--out", default="results/llava_raw.json")
args = parser.parse_args()

# Windows into the stream: test is the full EMMI test split; the probe-train and
# calibration sets are prefixes of the train / valid windows.
SPLITS = {
    "test":  (split_offset("test", args.n_train, args.n_valid),  args.n_test),
    "train": (split_offset("train", args.n_train, args.n_valid), args.n_probe_train),
    "valid": (split_offset("valid", args.n_train, args.n_valid), args.n_calib),
}

raw = {s: stream_raw_samples(n, offset=off) for s, (off, n) in SPLITS.items()}
if args.fetch_only:
    raise SystemExit(0)

from transformers import AutoProcessor, LlavaForConditionalGeneration

DEVICE = "cuda"
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.padding_side = "left"      # last position = last prompt token
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16).to(DEVICE).eval()


def first_token_ids(words):
    ids = set()
    for w in words:
        for variant in (w, " " + w):
            toks = processor.tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
    return sorted(ids)


YES_IDS = first_token_ids(["Yes", "yes", "YES"])
NO_IDS  = first_token_ids(["No", "no", "NO"])
print(f"yes ids {YES_IDS}  no ids {NO_IDS}")


@torch.no_grad()
def forward(images, caps):
    prompts = [PROMPT.format(cap=c) for c in caps]
    inp = processor(images=images, text=prompts, return_tensors="pt",
                    padding=True).to(DEVICE, torch.float16)
    out = model(**inp, output_hidden_states=True)
    logits = out.logits[:, -1].float()
    score = (torch.logsumexp(logits[:, YES_IDS], -1)
             - torch.logsumexp(logits[:, NO_IDS], -1))
    feat = out.hidden_states[-1][:, -1].float()
    return score.cpu().numpy(), feat.cpu().numpy()


def extract(split):
    """Zero-shot scores + probe features for every pair in a split (cached)."""
    os.makedirs(args.feat_dir, exist_ok=True)
    path = os.path.join(args.feat_dir, f"{split}_{SPLITS[split][0]}_{SPLITS[split][1]}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["score"], d["feat"], d["label"]

    pairs, caps = build_pairs(raw[split], split)
    scores, feats, labels = [], [], []
    t0 = time.time()
    for b in range(0, len(pairs), args.batch_size):
        chunk = pairs[b:b + args.batch_size]
        s, f = forward([decode(raw[split][i]["jpg"]) for i, _, _ in chunk],
                       [caps[c] for _, c, _ in chunk])
        scores.append(s); feats.append(f); labels += [l for _, _, l in chunk]
        if (b // args.batch_size) % 100 == 0:
            print(f"  {split}: {b + len(chunk)}/{len(pairs)} pairs "
                  f"({time.time() - t0:.0f}s)", flush=True)
    score, feat, label = np.concatenate(scores), np.concatenate(feats), np.array(labels)
    np.savez(path, score=score, feat=feat.astype(np.float16), label=label)
    return score, feat, label


def auc(score, label):
    # rank-based (Mann-Whitney) AUC
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    pos = label == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_threshold(score, label):
    cands = np.unique(score)
    accs = [((score > t) == label).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


def train_probe(Xtr, ytr, Xva, yva, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    norm = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE)
    Xtr_, Xva_, Xte_ = norm(Xtr), norm(Xva), norm(Xte)
    ytr_ = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)

    best = None
    for wd in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lin = torch.nn.Linear(Xtr.shape[1], 1).to(DEVICE)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                lin(Xtr_).squeeze(1), ytr_) + wd * lin.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)

        with torch.no_grad():
            va = ((lin(Xva_).squeeze(1) > 0).cpu().numpy() == yva).mean()
            te = ((lin(Xte_).squeeze(1) > 0).cpu().numpy() == yte).mean()
        print(f"  probe wd={wd:g}  valid {va*100:.2f}%  test {te*100:.2f}%")
        if best is None or va > best["valid_acc"]:
            best = {"wd": wd, "valid_acc": float(va), "test_acc": float(te)}
    return best


# ── Accuracy ──────────────────────────────────────────────────────────────────

print("\nExtracting zero-shot scores + probe features...")
s_te, f_te, y_te = extract("test")
s_va, f_va, y_va = extract("valid")
s_tr, f_tr, y_tr = extract("train")

thr = best_threshold(s_va, y_va)
zero_shot = {
    "acc_margin0":    float(((s_te > 0) == y_te).mean()),
    "acc_calibrated": float(((s_te > thr) == y_te).mean()),
    "threshold":      thr,
    "auc":            auc(s_te, y_te),
}
print(f"\nZero-shot: acc@0 {zero_shot['acc_margin0']*100:.2f}%  "
      f"acc@calib {zero_shot['acc_calibrated']*100:.2f}%  AUC {zero_shot['auc']:.4f}")

print("\nLinear probe on last-token hidden state:")
probe = train_probe(f_tr.astype(np.float32), y_tr, f_va.astype(np.float32), y_va,
                    f_te.astype(np.float32), y_te)
probe["n_train_pairs"] = int(len(y_tr))
print(f"Probe: test {probe['test_acc']*100:.2f}% (wd={probe['wd']:g})")


# ── Latency (batch 1, median-size test image) ────────────────────────────────

sizes = [len(s["jpg"]) for s in raw["test"]]
med_i = int(np.argsort(sizes)[len(sizes) // 2])
pairs, caps = build_pairs(raw["test"], "test")
jpg, cap = raw["test"][med_i]["jpg"], caps[med_i]

torch.cuda.reset_peak_memory_stats()
times = []
for r in range(args.warmup + args.n_runs):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    forward([decode(jpg)], [cap])
    torch.cuda.synchronize()
    if r >= args.warmup:
        times.append((time.perf_counter() - t0) * 1000)
latency = {"mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
           "note": "decode + preprocess + full LLaVA prefill, batch 1, includes hidden-state output"}
print(f"\nServer latency (batch 1): {latency['mean_ms']:.1f} ± {latency['std_ms']:.1f} ms, "
      f"peak mem {latency['peak_mem_gb']:.1f} GB")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump({"model": MODEL_ID, "prompt": PROMPT, "gpu": torch.cuda.get_device_name(0),
               "n_test_pairs": int(len(y_te)), "zero_shot": zero_shot,
               "linear_probe": probe, "latency": latency}, f, indent=2)
print(f"Saved → {args.out}")
