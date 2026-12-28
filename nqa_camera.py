"""
NuScenes-QA camera features: CLIP ViT-B/32 (EMMI's COCO image encoder) on the 6 keyframe camera
images of every nuScenes trainval sample. The authors released LiDAR (CenterPoint) features only,
so this is the second edge modality for the fusion experiments.

Streams each nuScenes blob archive (no images are written to disk): keeps the keyframe CAM_* JPEGs,
decodes them at reduced resolution (JPEG DCT scaling), squashes the full field of view to 224x224
(no center crop, which would drop ~45% of each 16:9 frame), and stores the projected 512-d embedding.

Output (resumable; archives already done are skipped):
  cam_feats.npy    fp16 [S, 6, 512], zeros where an image is missing
  cam_tokens.json  sample_token per row (training scripts join on token, not row order)
  cam_progress.json

Usage:
    python3 nqa_camera.py --meta META_DIR --urls urls.txt --out OUT_DIR
META_DIR holds sample_data.json from v1.0-trainval_meta; urls.txt has one blob archive URL per line.
"""

import argparse
import io
import json
import os
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

parser = argparse.ArgumentParser()
parser.add_argument("--meta", required=True)
parser.add_argument("--urls", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--model", default="openai/clip-vit-base-patch32")
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--limit", type=int, default=0, help="smoke test: stop each archive after N images")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# keyframe camera file -> (row, camera); one row per sample
sd = json.load(open(f"{args.meta}/sample_data.json"))
cam_files = [r for r in sd if r["is_key_frame"] and r["filename"].startswith("samples/CAM_")]
tokens = sorted({r["sample_token"] for r in cam_files})
row = {t: i for i, t in enumerate(tokens)}
where = {r["filename"]: (row[r["sample_token"]], CAMS.index(r["filename"].split("/")[1])) for r in cam_files}
del sd
print(f"{len(tokens)} samples, {len(where)} keyframe camera images", flush=True)

feats_path, prog_path = f"{args.out}/cam_feats.npy", f"{args.out}/cam_progress.json"
feats = np.load(feats_path) if os.path.exists(feats_path) else np.zeros((len(tokens), len(CAMS), 512), np.float16)
done = json.load(open(prog_path)) if os.path.exists(prog_path) else []
json.dump(tokens, open(f"{args.out}/cam_tokens.json", "w"))

clip = CLIPModel.from_pretrained(args.model)
vision, proj = clip.vision_model.to(dev).eval().half(), clip.visual_projection.to(dev).eval().half()


def decode(data):
    im = Image.open(io.BytesIO(data))
    im.draft("RGB", (448, 252))                                         # DCT-domain downscale, fast
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)            # squash: keep the full view
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


@torch.no_grad()
def encode(batch):
    x = torch.stack([decode_out.result() for decode_out in batch[1]]).float().div(255)
    x = ((x - MEAN) / STD).to(dev).half()
    z = proj(vision(pixel_values=x).pooler_output).float().cpu().numpy().astype(np.float16)
    for (r, c), v in zip(batch[0], z):
        feats[r, c] = v


pool = ThreadPoolExecutor(args.workers)
urls = [u.strip() for u in open(args.urls) if u.strip()]
for k, url in enumerate(urls):
    name = url.split("?")[0].rsplit("/", 1)[-1]
    if name in done:
        print(f"[{k + 1}/{len(urls)}] {name}: already done", flush=True)
        continue
    t0, n, keys, futs = time.time(), 0, [], []
    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
        for m in tar:
            fn = m.name.lstrip("./")
            if fn not in where:
                continue                                                # sweeps, LiDAR, radar: skipped
            keys.append(where[fn]); futs.append(pool.submit(decode, tar.extractfile(m).read()))
            n += 1
            if len(keys) == args.batch:
                encode((keys, futs)); keys, futs = [], []
            if n % 5000 == 0:
                print(f"  {name}: {n} images ({time.time() - t0:.0f}s)", flush=True)
            if args.limit and n >= args.limit:
                break
    if keys:
        encode((keys, futs))
    np.save(feats_path, feats)
    if not args.limit:
        done.append(name)
        json.dump(done, open(prog_path, "w"))
    have = (np.abs(feats).sum(-1) > 0).sum()
    print(f"[{k + 1}/{len(urls)}] {name}: {n} images in {time.time() - t0:.0f}s; "
          f"total {have}/{len(where)} ({100 * have / len(where):.1f}%)", flush=True)

have = np.abs(feats).sum(-1) > 0
print(f"done: {have.sum()}/{len(where)} images, {have.all(1).sum()}/{len(tokens)} samples with all 6 cameras")
