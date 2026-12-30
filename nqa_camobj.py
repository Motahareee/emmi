"""
NuScenes-QA object-level camera features: for each of the first 100 CenterPoint objects of a sample (the same
objects, in the same order, as nqa_mcan.py's feature cache), project its 3D box into the 6 keyframe cameras,
crop it from the camera where it is largest, and encode the crop with CLIP ViT-B/32 (EMMI's image encoder).
Objects visible in no camera keep an all-zero vector.

Box convention, checked against nuScenes ground truth (147 matched boxes, median errors): LiDAR frame,
[x, y, z_bottom, length, width, height, yaw]; BEV 0.15 m, z +0.07 m (z = centre would be -1.34 m), yaw 1.4°.

Two passes:
  1. geometry: LiDAR → ego → global → ego(camera time) → camera → pixels, per object and camera; keep the
     camera with the largest clipped 2D box (≥ 4 px per side), store that box padded by 10% for context
  2. stream each nuScenes keyframe archive (no images on disk), crop the objects assigned to each image,
     squash each crop to 224x224, encode

Output (resumable per archive): cam_obj_feats.npy fp16 [S, 100, 512], cam_obj_tokens.json (row order = the
feature cache's tokens.json), cam_obj_progress.json.

Usage:
    python3 nqa_camobj.py --cache-dir CACHE --meta META_DIR --urls urls.txt --out OUT_DIR
CACHE is nqa_mcan.py's feature cache (tokens.json, feats.npy, boxes.npy); META_DIR holds sample_data.json,
ego_pose.json and calibrated_sensor.json from v1.0-trainval_meta.
"""

import argparse
import gc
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
W, H, SCALE, PAD, MIN_PX = 1600, 900, 2, 0.1, 4            # images decoded at 1/SCALE resolution
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--meta", required=True)
parser.add_argument("--urls", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--model", default="openai/clip-vit-base-patch32")
parser.add_argument("--batch", type=int, default=512)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--limit", type=int, default=0, help="smoke test: stop each archive after N images")
parser.add_argument("--dump-crops", type=int, default=0, help="debug: save the first N crops as JPEGs")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── pass 1: which camera sees each object, and where ────────────────────────

def quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_corners(b):                                                 # b: [n, 7] → [n, 8, 3]
    x, y, z, l, w, h, yaw = b.T
    sx, sy, sz = np.array([1, 1, -1, -1, 1, 1, -1, -1]), np.array([1, -1, -1, 1, 1, -1, -1, 1]), \
        np.array([1, 1, 1, 1, 0, 0, 0, 0])
    dx, dy, dz = sx * l[:, None] / 2, sy * w[:, None] / 2, sz * h[:, None]          # z is the box bottom
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return np.stack([x[:, None] + c * dx - s * dy, y[:, None] + s * dx + c * dy, z[:, None] + dz], -1)


tokens = json.load(open(args.cache_dir + "/tokens.json"))
row = {t: i for i, t in enumerate(tokens)}
boxes = np.load(args.cache_dir + "/boxes.npy")                       # [S, 100, 7]
present = np.abs(np.load(args.cache_dir + "/feats.npy", mmap_mode="r")).sum(-1) > 0
n_obj = boxes.shape[1]

sd = json.load(open(f"{args.meta}/sample_data.json"))
key = {}                                                            # (sample_token, channel) → sample_data
for r in sd:
    if r["is_key_frame"] and r["sample_token"] in row and r["filename"].startswith("samples/"):
        ch = r["filename"].split("/")[1]
        if ch == "LIDAR_TOP" or ch in CAMS:
            key[(r["sample_token"], ch)] = r
del sd; gc.collect()
need = {r["ego_pose_token"] for r in key.values()}
ep = {r["token"]: r for r in json.load(open(f"{args.meta}/ego_pose.json")) if r["token"] in need}
cs = {r["token"]: r for r in json.load(open(f"{args.meta}/calibrated_sensor.json"))}
gc.collect()

crop_box = np.zeros((len(tokens), n_obj, 4), np.int32)              # full-resolution pixels, padded
crop_cam = np.full((len(tokens), n_obj), -1, np.int8)
t0 = time.time()
for s, tok in enumerate(tokens):
    lid = key.get((tok, "LIDAR_TOP"))
    m = present[s]
    if lid is None or not m.any():
        continue
    cl, el = cs[lid["calibrated_sensor_token"]], ep[lid["ego_pose_token"]]
    pts = box_corners(boxes[s, m].astype(np.float64)).reshape(-1, 3)
    glob_ = (pts @ quat(cl["rotation"]).T + cl["translation"]) @ quat(el["rotation"]).T + el["translation"]
    best = np.zeros(m.sum())
    for c, ch in enumerate(CAMS):
        cam = key.get((tok, ch))
        if cam is None:
            continue
        ec, cc = ep[cam["ego_pose_token"]], cs[cam["calibrated_sensor_token"]]
        p = ((glob_ - ec["translation"]) @ quat(ec["rotation"]) - cc["translation"]) @ quat(cc["rotation"])
        p = p.reshape(-1, 8, 3)
        front = p[..., 2] > 0.1
        uv = (p @ np.array(cc["camera_intrinsic"]).T)[..., :2] / np.clip(p[..., 2:3], 0.1, None)
        big = 1e6
        x0 = np.where(front, uv[..., 0], big).min(1).clip(0, W); x1 = np.where(front, uv[..., 0], -big).max(1).clip(0, W)
        y0 = np.where(front, uv[..., 1], big).min(1).clip(0, H); y1 = np.where(front, uv[..., 1], -big).max(1).clip(0, H)
        ok = front.sum(1) >= 2
        area = np.where(ok & (x1 - x0 >= MIN_PX) & (y1 - y0 >= MIN_PX), (x1 - x0) * (y1 - y0), 0)
        win = area > best
        if win.any():
            best[win] = area[win]
            px, py = PAD * (x1 - x0), PAD * (y1 - y0)
            bx = np.stack([x0 - px, y0 - py, x1 + px, y1 + py], 1).clip(0, [W, H, W, H]).round().astype(np.int32)
            idx = np.flatnonzero(m)[win]
            crop_box[s, idx], crop_cam[s, idx] = bx[win], c
    if s % 5000 == 0:
        print(f"  geometry {s}/{len(tokens)} samples ({time.time() - t0:.0f}s)", flush=True)
vis = crop_cam >= 0
print(f"geometry: {vis.sum()}/{present.sum()} objects visible in a camera ({100 * vis.sum() / present.sum():.1f}%)", flush=True)

# image file → (row, camera) for the images that have objects assigned
assigned = {}
for (tok, ch), r in key.items():
    if ch in CAMS:
        s, c = row[tok], CAMS.index(ch)
        if (crop_cam[s] == c).any():
            assigned[r["filename"]] = (s, c)
del key, ep; gc.collect()


# ── pass 2: stream images, crop, encode ─────────────────────────────────────

feats_path, prog_path = f"{args.out}/cam_obj_feats.npy", f"{args.out}/cam_obj_progress.json"
feats = np.load(feats_path) if os.path.exists(feats_path) else np.zeros((len(tokens), n_obj, 512), np.float16)
done = json.load(open(prog_path)) if os.path.exists(prog_path) else []
json.dump(tokens, open(f"{args.out}/cam_obj_tokens.json", "w"))

clip = CLIPModel.from_pretrained(args.model)
vision, proj = clip.vision_model.to(dev).eval().half(), clip.visual_projection.to(dev).eval().half()
n_dumped = 0


def crops_of(data, s, c):
    im = Image.open(io.BytesIO(data))
    im.draft("RGB", (W // SCALE, H // SCALE))                           # DCT-domain downscale
    im = im.convert("RGB")
    f = im.size[0] / W
    out = []
    for o in np.flatnonzero(crop_cam[s] == c):
        x0, y0, x1, y1 = (crop_box[s, o] * f).round().astype(int)
        x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
        cr = im.crop((x0, y0, x1, y1)).resize((224, 224), Image.BICUBIC)
        out.append(((s, o), torch.from_numpy(np.asarray(cr).copy()).permute(2, 0, 1)))
    return out


@torch.no_grad()
def encode(items):
    global n_dumped
    if n_dumped < args.dump_crops:
        for (s, o), x in items[:args.dump_crops - n_dumped]:
            Image.fromarray(x.permute(1, 2, 0).numpy()).save(f"{args.out}/crop_{s}_{o}.jpg"); n_dumped += 1
    x = torch.stack([x for _, x in items]).float().div(255)
    x = ((x - MEAN) / STD).to(dev).half()
    z = proj(vision(pixel_values=x).pooler_output).float().cpu().numpy().astype(np.float16)
    for ((s, o), _), v in zip(items, z):
        feats[s, o] = v


pool = ThreadPoolExecutor(args.workers)
urls = [u.strip() for u in open(args.urls) if u.strip()]
for k, url in enumerate(urls):
    name = url.split("?")[0].rsplit("/", 1)[-1]
    if name in done:
        print(f"[{k + 1}/{len(urls)}] {name}: already done", flush=True)
        continue
    t0, n_img, pending, buf = time.time(), 0, [], []

    def drain(block):
        global buf
        while pending and (block or pending[0].done()):
            buf += pending.pop(0).result()
            while len(buf) >= args.batch:
                encode(buf[:args.batch]); buf = buf[args.batch:]

    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
        for m in tar:
            fn = m.name.lstrip("./")
            if fn not in assigned:
                continue
            pending.append(pool.submit(crops_of, tar.extractfile(m).read(), *assigned[fn]))
            n_img += 1
            if len(pending) > 4 * args.workers:
                drain(block=False)
                if len(pending) > 16 * args.workers:
                    pending[0].result()
            if n_img % 5000 == 0:
                print(f"  {name}: {n_img} images ({time.time() - t0:.0f}s)", flush=True)
            if args.limit and n_img >= args.limit:
                break
    drain(block=True)
    if buf:
        encode(buf); buf = []
    np.save(feats_path, feats)
    if not args.limit:
        done.append(name)
        json.dump(done, open(prog_path, "w"))
    have = (np.abs(feats).sum(-1) > 0).sum()
    print(f"[{k + 1}/{len(urls)}] {name}: {n_img} images in {time.time() - t0:.0f}s; "
          f"objects encoded {have}/{vis.sum()} ({100 * have / vis.sum():.1f}%)", flush=True)

have = np.abs(feats).sum(-1) > 0
print(f"done: {have.sum()}/{vis.sum()} visible objects encoded; {present.sum() - vis.sum()} objects in no camera stay zero")
