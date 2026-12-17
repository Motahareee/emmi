"""
Cosine-similarity baseline — is COCO image-text matching trivially solvable at the edge?

The edge already computes both encoder embeddings, so it can score a pair with
cos(t, v) and threshold it: a 1-bit decision, no compressor, no server. The
threshold is chosen on the validation pairs and applied once to the test pairs.
Scored on exactly EMMI's pairs (emma/data/coco_raw.py) with EMMI's preprocessing
(224x224 resize as in coco._stream_samples, then the encoder's processor).

Usage (raw caches built first with cache_raw_from_shards.py):
    python3 eval_cosine_baseline.py --encoders clip mobileclip
"""

import argparse
import json
import os

import numpy as np
import torch

from emma.data.coco_raw import stream_raw_samples, build_pairs, split_offset, decode

parser = argparse.ArgumentParser()
parser.add_argument("--n-train", type=int, default=72_000)
parser.add_argument("--n-valid", type=int, default=5_000)
parser.add_argument("--n-test",  type=int, default=5_000)
parser.add_argument("--encoders", nargs="+", default=["clip", "mobileclip"])
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--out", default="results/cosine_baseline.json")
args = parser.parse_args()

torch.set_num_threads(os.cpu_count())
SIZES = {"valid": args.n_valid, "test": args.n_test}


def load_encoder(name):
    """Returns (encode_images(list[PIL]) -> [B,512], encode_texts(list[str]) -> [B,512])."""
    if name == "clip":
        from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer
        ckpt = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(ckpt).eval()
        proc, tok = CLIPImageProcessor.from_pretrained(ckpt), CLIPTokenizer.from_pretrained(ckpt)

        # same computation as emma/encoders/{image,text}_encoder.py
        def enc_img(ims):
            pv = proc(images=ims, return_tensors="pt")["pixel_values"]
            return model.visual_projection(model.vision_model(pixel_values=pv).pooler_output)

        def enc_txt(caps):
            t = tok(caps, max_length=64, padding="max_length", truncation=True, return_tensors="pt")
            out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
            return model.text_projection(out.pooler_output)
        return enc_img, enc_txt

    from emma.encoders.mobileclip_encoder import _load_model, build_mobileclip_processors
    model, _ = _load_model()
    model.eval()
    proc, tok = build_mobileclip_processors()

    def enc_img(ims):
        return model.encode_image(proc(images=ims)["pixel_values"], normalize=False)

    def enc_txt(caps):
        return model.encode_text(tok(caps)["input_ids"], normalize=False)
    return enc_img, enc_txt


@torch.no_grad()
def embed(fn, items):
    out = []
    for b in range(0, len(items), args.batch_size):
        out.append(torch.as_tensor(fn(items[b:b + args.batch_size])).float())
    return torch.nn.functional.normalize(torch.cat(out), dim=-1)


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    pos = label == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_threshold(score, label):
    cands = np.unique(score)
    accs = [((score > t) == label).mean() for t in cands]
    i = int(np.argmax(accs))
    return float(cands[i]), float(accs[i])


data = {}
for split, n in SIZES.items():
    raw = stream_raw_samples(n, offset=split_offset(split, args.n_train, args.n_valid))
    pairs, caps = build_pairs(raw, split)
    images = [decode(s["jpg"]).resize((224, 224)) for s in raw]   # as coco._stream_samples
    data[split] = (images, caps, pairs)
    print(f"{split}: {len(raw)} images → {len(pairs)} pairs")

results = {}
for name in args.encoders:
    print(f"\n── {name} ──")
    enc_img, enc_txt = load_encoder(name)
    scores = {}
    for split, (images, caps, pairs) in data.items():
        v = embed(enc_img, images)
        t = embed(enc_txt, caps)
        s = np.array([float(v[i] @ t[c]) for i, c, _ in pairs])
        y = np.array([l for _, _, l in pairs])
        scores[split] = (s, y)

    thr, val_acc = best_threshold(*scores["valid"])
    s_te, y_te = scores["test"]
    test_acc = float(((s_te > thr) == y_te).mean())
    _, oracle = best_threshold(s_te, y_te)
    results[name] = {"threshold_from_valid": thr, "valid_acc": val_acc,
                     "test_acc": test_acc, "test_auc": auc(s_te, y_te),
                     "test_acc_oracle_threshold": oracle,
                     "payload_bits": 1}
    print(f"  threshold {thr:.4f} (valid acc {val_acc*100:.2f}%)")
    print(f"  TEST acc {test_acc*100:.2f}%   AUC {results[name]['test_auc']:.4f}   "
          f"(oracle threshold: {oracle*100:.2f}%)")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump({"n_pairs": {k: len(v[2]) for k, v in data.items()}, "results": results}, f, indent=2)
print(f"\nSaved → {args.out}")
