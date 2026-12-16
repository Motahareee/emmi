"""
Baseline A — raw-data offload with the SAME EMMI model run server-side.

The edge sends the raw image + caption; the server runs the encoders, match
fusion, projection and LLM.  Accuracy is identical to the "No Compression"
row by construction (same computation, different placement), so this script
measures only what changes:

  1. Payload  — real per-pair bytes over the test pairs:
       - original COCO JPEG (what a camera would produce)
       - JPEG re-encoded at the encoder's input resolution (q=90, q=75),
         i.e. the smallest raw image an edge would plausibly send
       - caption UTF-8 bytes
     and the resulting transmission time at the paper's four link bandwidths.
  2. Edge-side cost of the resized variants (resize + JPEG encode, 1 CPU thread).
  3. Server-side cost of moving the encoders to the server: JPEG decode +
     preprocess + tokenize + image/text encoders + fusion, batch 1, on GPU.

Usage:
    python3 eval_raw_offload.py --fetch-only            # login node (internet)
    python3 eval_raw_offload.py --n-runs 200 --warmup 30
"""

import argparse
import io
import json
import time

import numpy as np
import torch
from PIL import Image

from emma.data.coco import N_TRAIN, N_VALID, N_TEST
from emma.data.coco_raw import stream_raw_samples, build_pairs, split_offset, decode
from emma.alignment.cross_modal import CrossModalAlignment

BANDWIDTHS_MBPS = {"IoT": 0.1, "LTE": 10, "WiFi": 50, "5G": 100}
EMMI_PAYLOAD_B  = 256        # 64-dim fp32 latent
UNCOMP_PAYLOAD_B = 8192      # 2048-dim fp32 match-fused vector

parser = argparse.ArgumentParser()
parser.add_argument("--n-train", type=int, default=72_000)
parser.add_argument("--n-valid", type=int, default=5_000)
parser.add_argument("--n-test",  type=int, default=5_000)
parser.add_argument("--n-runs",  type=int, default=200)
parser.add_argument("--warmup",  type=int, default=30)
parser.add_argument("--fetch-only", action="store_true",
                    help="only stream + cache raw test samples, then exit")
parser.add_argument("--payload-only", action="store_true",
                    help="skip edge/server timing (e.g. on non-target hardware)")
parser.add_argument("--skip-mobileclip", action="store_true")
parser.add_argument("--out", default="results/raw_offload.json")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def timeit(fn, warmup, n_runs):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n_runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    a = np.array(times)
    return float(a.mean()), float(a.std())


def jpeg_bytes(img: Image.Image, size: int, quality: int) -> bytes:
    buf = io.BytesIO()
    img.resize((size, size)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95))}


def tx_ms(n_bytes):
    return {k: n_bytes * 8 / (mbps * 1e6) * 1000 for k, mbps in BANDWIDTHS_MBPS.items()}


# ── 1. Payload ────────────────────────────────────────────────────────────────

offset = split_offset("test", args.n_train, args.n_valid)
raw = stream_raw_samples(args.n_test, offset=offset)
if args.fetch_only:
    raise SystemExit(0)


# Guard: raw stream must be index-aligned with the decoded cache EMMI was
# evaluated on (same captions per sample), otherwise pairs would differ.
import os, pickle
from emma.data.coco import CACHE_DIR
dec_cache = os.path.join(CACHE_DIR, f"samples_{offset}_{args.n_test}.pkl")
if os.path.exists(dec_cache):
    with open(dec_cache, "rb") as f:
        dec = pickle.load(f)
    assert len(dec) == len(raw) and all(
        d["captions"] == r["captions"] for d, r in zip(dec, raw)), \
        "raw stream not aligned with EMMI's decoded test cache"
    print(f"Aligned with {dec_cache}: OK")
    del dec
else:
    print(f"WARNING: {dec_cache} not found — alignment with EMMI test set unchecked")

pairs, captions = build_pairs(raw, "test")
print(f"Test split: {len(raw)} images → {len(pairs)} pairs (offset={offset})")

print("Re-encoding test images at encoder resolution...")
resized = {}                                  # variant → per-image bytes
for size in (224, 256):
    for q in (90, 75):
        resized[f"jpeg{size}_q{q}"] = [len(jpeg_bytes(decode(s["jpg"]), size, q))
                                       for s in raw]
img_bytes = {"jpeg_original": [len(s["jpg"]) for s in raw], **resized}
cap_bytes = [len(c.encode("utf-8")) for c in captions]

payload = {}
for name, per_img in img_bytes.items():
    per_pair = [per_img[i] + cap_bytes[c] for i, c, _ in pairs]
    payload[name] = {"bytes": stats(per_pair),
                     "tx_ms_at_mean": tx_ms(np.mean(per_pair)),
                     "x_vs_emmi_256B": float(np.mean(per_pair) / EMMI_PAYLOAD_B)}
payload["caption_only"] = {"bytes": stats([cap_bytes[c] for _, c, _ in pairs])}
payload["uncompressed_fused_8192B"] = {"tx_ms_at_mean": tx_ms(UNCOMP_PAYLOAD_B)}
payload["emmi_256B"] = {"tx_ms_at_mean": tx_ms(EMMI_PAYLOAD_B)}

print("\nPAYLOAD PER PAIR (image + caption)")
for name, p in payload.items():
    if "bytes" in p:
        b = p["bytes"]
        print(f"  {name:<26s} mean {b['mean']:9.0f} B  median {b['median']:9.0f} B"
              + (f"   ({p['x_vs_emmi_256B']:.0f}x EMMI)" if "x_vs_emmi_256B" in p else ""))
    t = p.get("tx_ms_at_mean")
    if t:
        print(f"  {'' if 'bytes' in p else name:<26s} tx ms: " + "  ".join(f"{k} {v:.2f}" for k, v in t.items()))

if args.payload_only:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"n_test_images": len(raw), "n_test_pairs": len(pairs),
                   "payload": payload}, f, indent=2)
    print(f"\nSaved → {args.out}")
    raise SystemExit(0)

# Representative sample for timing: the median-size original JPEG
med_i = int(np.argsort(img_bytes["jpeg_original"])[len(raw) // 2])
sample_jpg, sample_cap = raw[med_i]["jpg"], captions[med_i]


# ── 2. Edge-side cost of resized variants (1 CPU thread) ─────────────────────

torch.set_num_threads(1)
edge = {}
print("\nEDGE: decode + resize + JPEG encode (1 CPU thread)")
for size in (224, 256):
    for q in (90, 75):
        m, s = timeit(lambda: jpeg_bytes(decode(sample_jpg), size, q),
                      args.warmup, args.n_runs)
        edge[f"jpeg{size}_q{q}"] = {"mean_ms": m, "std_ms": s}
        print(f"  jpeg{size}_q{q:<3d} {m:8.3f} ± {s:.3f} ms")


# ── 3. Server-side encoding cost (GPU, batch 1) ──────────────────────────────

torch.set_num_threads(4)
fusion = CrossModalAlignment(d_shared=512, fusion="match").to(DEVICE)
server = {}


def bench_encoder(name, proc, tok, enc_img, enc_txt):
    def preprocess():
        pv = proc(images=decode(sample_jpg), return_tensors="pt")["pixel_values"]
        t = tok(sample_cap, max_length=64, padding="max_length",   # EMMI's max_text_len
                truncation=True, return_tensors="pt")
        return pv, t

    pv, t = preprocess()
    pv = pv.to(DEVICE)
    ids, mask = t["input_ids"].to(DEVICE), t["attention_mask"].to(DEVICE)

    @torch.no_grad()
    def encode():
        return fusion(enc_txt(ids, mask), enc_img(pv))

    @torch.no_grad()
    def full():
        pv_, t_ = preprocess()
        return fusion(enc_txt(t_["input_ids"].to(DEVICE), t_["attention_mask"].to(DEVICE)),
                      enc_img(pv_.to(DEVICE)))

    res = {}
    for label, fn in (("decode+preprocess (CPU)", preprocess),
                      ("encoders+fusion (GPU)", encode),
                      ("total", full)):
        m, s = timeit(fn, args.warmup, args.n_runs)
        res[label] = {"mean_ms": m, "std_ms": s}
        print(f"  {name:<11s} {label:<26s} {m:8.3f} ± {s:.3f} ms")
    server[name] = res


print(f"\nSERVER: raw input → fused representation (batch 1, {DEVICE})")
from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
bench_encoder("CLIP",
              CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32"),
              CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32"),
              lambda pv: clip.get_image_features(pixel_values=pv),
              lambda ids, m: clip.get_text_features(input_ids=ids, attention_mask=m))
del clip

if not args.skip_mobileclip:
    from emma.encoders.mobileclip_encoder import _load_model, build_mobileclip_processors
    mc, _ = _load_model()
    mc = mc.to(DEVICE).eval()
    mc_proc, mc_tok = build_mobileclip_processors()
    bench_encoder("MobileCLIP", mc_proc, mc_tok,
                  lambda pv: mc.encode_image(pv, normalize=False),
                  lambda ids, m: mc.encode_text(ids, normalize=False))
    del mc


# ── Save ──────────────────────────────────────────────────────────────────────

import os
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump({"n_test_images": len(raw), "n_test_pairs": len(pairs),
               "device": DEVICE,
               "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
               "payload": payload, "edge": edge, "server": server}, f, indent=2)
print(f"\nSaved → {args.out}")
