"""
NuScenes-QA step 0 — reproduce the published MCAN-small baselines on one T4.

  --vis lidar : CenterPoint object features (paper: 59.5 overall on val)
  --vis none  : question-only, all object slots zeroed (paper: 53.4)
  --vis camera / lidar+camera : 6 CLIP camera embeddings per scene (nqa_camera.py) as extra
                tokens next to the objects, each with a learned per-camera embedding
  --vis lidar+camobj : per-object fusion, [LiDAR feature; CLIP crop of the same object (nqa_camobj.py)] per slot

The gap between the two is the accuracy that scene information is worth, i.e. the
range EMMI's compression has to work within. Faithful port of the official repo
(github.com/qiantianwen/NuScenes-QA, MIT): same tokenisation, GloVe-840B word
vectors (the source of spaCy's en_vectors_web_lg), first 100 objects with 512-d
feature + box[:7], MCAN-small with bbox embedding, CE(sum), Adam(0.9, 0.98, 1e-9),
lr 1e-4 with 3-epoch warmup and x0.2 decay at epochs 10 and 12, 13 epochs, batch 128.

Departures (do not change the computation): features cached as fp16; mixed precision
with attention scores masked/softmaxed in fp32; no model selection — the reported
number is the final epoch, since NuScenes-QA has no separate test split.

Usage:
    python3 nqa_mcan.py --data-dir DATA --cache-dir CACHE --vis lidar --seed 0
DATA holds NuScenes_{train,val}_questions.json and features.zip (CenterPoint/*.npz).
"""

import argparse
import io
import json
import math
import os
import random
import re
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nqa_pca import fused_pca_roundtrip, pca_roundtrip

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True)
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--glove", default="nqa_assets/glove_vocab.npz")
parser.add_argument("--answers", default="nqa_assets/answer_dict.json")
parser.add_argument("--vis", choices=["lidar", "none", "camera", "lidar+camera", "lidar+camobj"], default="lidar")
parser.add_argument("--camobj", default="auto", help="dir with cam_obj_feats.npy (auto: find under /kaggle/input)")
parser.add_argument("--camera", default="auto", help="dir with cam_feats.npy + cam_tokens.json (auto: find under /kaggle/input)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--prep-only", action="store_true", help="build the feature cache and exit")
parser.add_argument("--pca", type=int, default=0,
                    help="edge compression: each object -> D fp16 PCA coefficients, decoded at the server (0 = off)")
parser.add_argument("--pca-mode", choices=["joint", "separate"], default="joint",
                    help="lidar+camobj only: one PCA over both modalities (joint) or D/2 per modality (separate)")
parser.add_argument("--epochs", type=int, default=13)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--eval-every", type=int, default=3)
parser.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N scenes")
parser.add_argument("--no-amp", action="store_true")
parser.add_argument("--out", default="results/nqa")
args = parser.parse_args()

N_OBJ, FEAT_DIM, BOX_DIM, MAX_TOKEN = 100, 512, 7, 30
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda" and not args.no_amp

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True


# ── data ────────────────────────────────────────────────────────────────────

def words_of(q):
    return re.sub(r"([.,'!?\"()*#:;])", "", q.lower()).replace("-", " ").replace("/", " ").split()


def build_feature_cache(zip_path, tokens, cache):
    """First 100 objects per scene, as NuScenes_QA.load_obj_feats (empty → all-zero)."""
    feats = np.zeros((len(tokens), N_OBJ, FEAT_DIM), np.float16)
    boxes = np.zeros((len(tokens), N_OBJ, BOX_DIM), np.float32)
    idx = {t: i for i, t in enumerate(tokens)}
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        names = {n.split("/")[-1][:-4]: n for n in z.namelist() if n.endswith(".npz")}
        for k, tok in enumerate(tokens):
            det = np.load(io.BytesIO(z.read(names[tok])), allow_pickle=True)["results"][:N_OBJ]
            if len(det):
                feats[idx[tok], :len(det)] = np.stack([o["feats"] for o in det])
                boxes[idx[tok], :len(det)] = np.stack([o["box"][:BOX_DIM] for o in det])
            if k % 5000 == 0:
                print(f"  cached {k}/{len(tokens)} scenes ({time.time() - t0:.0f}s)", flush=True)
    np.save(cache + "/feats.npy", feats); np.save(cache + "/boxes.npy", boxes)
    json.dump(tokens, open(cache + "/tokens.json", "w"))


qa = {s: json.load(open(f"{args.data_dir}/NuScenes_{s}_questions.json"))["questions"] for s in ("train", "val")}
assert (len(qa["train"]), len(qa["val"])) == (376_604, 83_337), "unexpected question files"

os.makedirs(args.cache_dir, exist_ok=True)
if not os.path.exists(args.cache_dir + "/tokens.json"):
    all_tokens = sorted({q["sample_token"] for s in qa for q in qa[s]})
    if args.limit:
        all_tokens = all_tokens[:args.limit]
    print(f"building feature cache for {len(all_tokens)} scenes …")
    build_feature_cache(f"{args.data_dir}/features.zip", all_tokens, args.cache_dir)
if args.prep_only:
    print("feature cache ready"); raise SystemExit(0)
tokens = json.load(open(args.cache_dir + "/tokens.json"))
scene_ix = {t: i for i, t in enumerate(tokens)}

if args.limit:   # smoke test: the cache holds only the first N scenes
    qa = {s: [q for q in v if q["sample_token"] in scene_ix] for s, v in qa.items()}

glove = np.load(args.glove)
token2ix = {w: i for i, w in enumerate(glove["words"].tolist())}   # PAD, UNK, CLS, then first-appearance order
ans2ix = json.load(open(args.answers))[0]


def encode(split):
    q_ix = np.zeros((len(qa[split]), MAX_TOKEN), np.int64)
    for n, q in enumerate(qa[split]):
        for i, w in enumerate(words_of(q["question"])[:MAX_TOKEN]):
            q_ix[n, i] = token2ix.get(w, token2ix["UNK"])
    s_ix = np.array([scene_ix[q["sample_token"]] for q in qa[split]])
    a_ix = np.array([ans2ix[str(q["answer"])] for q in qa[split]])
    return torch.from_numpy(q_ix).to(dev), torch.from_numpy(s_ix).to(dev), torch.from_numpy(a_ix).to(dev)


data = {s: encode(s) for s in ("train", "val")}
use_lidar, use_cam, use_camobj = args.vis in ("lidar", "lidar+camera", "lidar+camobj"), "camera" in args.vis, args.vis == "lidar+camobj"
if use_lidar:
    # whole feature table lives on the GPU (3.5 GB fp16) so batches are a single gather
    feats = torch.from_numpy(np.load(args.cache_dir + "/feats.npy")).to(dev)
    boxes = torch.from_numpy(np.load(args.cache_dir + "/boxes.npy")).to(dev)
if use_camobj:                                                      # same objects, same order as the cache
    obj_dir = args.camobj
    if obj_dir == "auto":
        found = [r for r, _, fs in os.walk("/kaggle/input", followlinks=True) if "cam_obj_feats.npy" in fs]
        assert found, "cam_obj_feats.npy not found under /kaggle/input: attach the nqa-camobj dataset"
        obj_dir = found[0]
    assert json.load(open(obj_dir + "/cam_obj_tokens.json")) == tokens, "object camera features: token order differs"
    camobj = torch.from_numpy(np.load(obj_dir + "/cam_obj_feats.npy")).to(dev)                     # [S, 100, 512]
    print(f"object camera features: {tuple(camobj.shape)} from {obj_dir}, "
          f"{(camobj.abs().sum(-1) > 0).float().mean().item():.3f} of slots filled")
if use_cam:                                                         # rows joined on sample_token
    cam_dir = args.camera
    if cam_dir == "auto":                                           # attached Kaggle dataset, any mount layout
        found = [r for r, _, fs in os.walk("/kaggle/input", followlinks=True) if "cam_feats.npy" in fs]
        assert found, "cam_feats.npy not found under /kaggle/input: attach the nqa-camera dataset"
        cam_dir = found[0]
    cam_tok = {t: i for i, t in enumerate(json.load(open(cam_dir + "/cam_tokens.json")))}
    cam = torch.from_numpy(np.load(cam_dir + "/cam_feats.npy")[[cam_tok[t] for t in tokens]]).to(dev)   # [S, 6, 512]
    print(f"camera features: {tuple(cam.shape)} from {cam_dir}")


compression = None
if args.pca:
    assert args.vis in ("lidar", "lidar+camobj")
    compression = (fused_pca_roundtrip(feats, camobj, boxes, data["train"][1], args.pca, args.pca_mode) if use_camobj
                   else pca_roundtrip(feats, boxes, data["train"][1], args.pca))
    print("PCA edge compression:", compression)
print(f"train {len(qa['train'])} / val {len(qa['val'])} questions, vis={args.vis}, device={dev}, amp={amp}")


def scene_batch(s_ix):
    if use_lidar:
        obj, box = feats[s_ix].float(), boxes[s_ix]
        if use_camobj:
            obj = torch.cat([obj, camobj[s_ix].float()], -1)
    else:
        obj, box = torch.zeros(len(s_ix), N_OBJ, FEAT_DIM, device=dev), torch.zeros(len(s_ix), N_OBJ, BOX_DIM, device=dev)
    return (obj, box, cam[s_ix].float()) if use_cam else (obj, box)


# ── MCAN-small (port of src/models/mcan, MIT) ───────────────────────────────

HID, FF, HEADS, LAYERS, DROP, FLAT_OUT = 512, 2048, 8, 6, 0.1, 1024


def make_mask(x):
    return (x.abs().sum(-1) == 0).unsqueeze(1).unsqueeze(2)


class LayerNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.eps, self.a_2, self.b_2 = eps, nn.Parameter(torch.ones(size)), nn.Parameter(torch.zeros(size))

    def forward(self, x):                                                # fp32: std overflows fp16 under AMP
        x = x.float()
        return self.a_2 * (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + self.eps) + self.b_2


class MLP(nn.Module):
    def __init__(self, i, m, o):
        super().__init__()
        self.fc, self.drop, self.linear = nn.Linear(i, m), nn.Dropout(DROP), nn.Linear(m, o)

    def forward(self, x):
        return self.linear(self.drop(F.relu(self.fc(x))))


class MHAtt(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_v, self.linear_k, self.linear_q, self.linear_merge = (nn.Linear(HID, HID) for _ in range(4))
        self.dropout = nn.Dropout(DROP)

    def forward(self, v, k, q, mask):
        b = q.size(0)
        split = lambda x: x.view(b, -1, HEADS, HID // HEADS).transpose(1, 2)
        v, k, q = split(self.linear_v(v)), split(self.linear_k(k)), split(self.linear_q(q))
        with torch.autocast(q.device.type, enabled=False):              # autocast would recast the matmul to fp16
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.size(-1))   # fp32: q·k and -1e9 overflow fp16
        att = self.dropout(F.softmax(scores.masked_fill(mask, -1e9), dim=-1)).to(v.dtype)
        return self.linear_merge((att @ v).transpose(1, 2).reshape(b, -1, HID))


class SA(nn.Module):
    def __init__(self):
        super().__init__()
        self.mhatt, self.ffn = MHAtt(), MLP(HID, FF, HID)
        self.d1, self.n1, self.d2, self.n2 = nn.Dropout(DROP), LayerNorm(HID), nn.Dropout(DROP), LayerNorm(HID)

    def forward(self, y, m):
        y = self.n1(y + self.d1(self.mhatt(y, y, y, m)))
        return self.n2(y + self.d2(self.ffn(y)))


class SGA(nn.Module):
    def __init__(self):
        super().__init__()
        self.mhatt1, self.mhatt2, self.ffn = MHAtt(), MHAtt(), MLP(HID, FF, HID)
        self.d1, self.n1, self.d2, self.n2 = nn.Dropout(DROP), LayerNorm(HID), nn.Dropout(DROP), LayerNorm(HID)
        self.d3, self.n3 = nn.Dropout(DROP), LayerNorm(HID)

    def forward(self, x, y, xm, ym):
        x = self.n1(x + self.d1(self.mhatt1(x, x, x, xm)))
        x = self.n2(x + self.d2(self.mhatt2(y, y, x, ym)))
        return self.n3(x + self.d3(self.ffn(x)))


class AttFlat(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp, self.linear_merge = MLP(HID, 512, 1), nn.Linear(HID, FLAT_OUT)

    def forward(self, x, m):
        att = F.softmax(self.mlp(x).float().masked_fill(m.squeeze(1).squeeze(1).unsqueeze(2), -1e9), dim=1)
        return self.linear_merge((att * x.float()).sum(1))                # fp32 pooling over 100 objects


class Net(nn.Module):
    def __init__(self, emb, n_ans):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.from_numpy(emb).float(), freeze=False)
        self.lstm = nn.LSTM(300, HID, batch_first=True)
        self.bbox_linear, self.obj_linear = nn.Linear(BOX_DIM, 512), nn.Linear(FEAT_DIM * (1 + use_camobj) + 512, HID)
        self.enc, self.dec = nn.ModuleList(SA() for _ in range(LAYERS)), nn.ModuleList(SGA() for _ in range(LAYERS))
        self.attflat_img, self.attflat_lang = AttFlat(), AttFlat()
        self.proj_norm, self.proj = LayerNorm(FLAT_OUT), nn.Linear(FLAT_OUT, n_ans)
        if use_cam:                                                     # created last: LiDAR-only init unchanged
            self.cam_linear, self.cam_pos = nn.Linear(512, HID), nn.Parameter(torch.zeros(6, HID))

    def forward(self, obj, box, q_ix, cam=None):
        lm, om = make_mask(q_ix.unsqueeze(2)), make_mask(obj)
        lang, _ = self.lstm(self.embedding(q_ix))
        x = self.obj_linear(torch.cat([obj, self.bbox_linear(box)], -1))
        if cam is not None:                                             # camera tokens join the object set
            x = torch.cat([x, self.cam_linear(cam) + self.cam_pos], 1)
            om = torch.cat([om, make_mask(cam)], -1)
        for enc in self.enc:
            lang = enc(lang, lm)
        for dec in self.dec:
            x = dec(x, lang, om, lm)
        return self.proj(self.proj_norm(self.attflat_lang(lang, lm) + self.attflat_img(x, om)))


# ── train / eval ────────────────────────────────────────────────────────────

net = Net(glove["emb"], len(ans2ix)).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
scaler = torch.amp.GradScaler(enabled=amp)
n_train, bs = len(qa["train"]), args.batch_size
steps_per_epoch = n_train // bs                                     # drop_last=True


def lr_at(step, lr_base, warm=3):                                  # WarmupOptimizer.rate
    span = n_train / bs * (warm + 1)
    for frac, k in ((0.25, 1), (0.5, 2), (0.75, 3)):
        if step <= int(span * frac):
            return lr_base * k / (warm + 1)
    return lr_base


@torch.no_grad()
def evaluate():
    net.eval()
    q_ix, s_ix, a_ix = data["val"]
    pred = []
    for b in range(0, len(q_ix), 256):
        with torch.autocast(dev.type, enabled=amp):
            sb = scene_batch(s_ix[b:b + 256])
            pred.append(net(sb[0], sb[1], q_ix[b:b + 256], *sb[2:]).argmax(-1))
    correct = (torch.cat(pred) == a_ix).cpu().numpy()
    by = defaultdict(list)
    for c, q in zip(correct, qa["val"]):
        by["Overall"].append(c); by[q["template_type"]].append(c); by[f"{q['template_type']}_{q['num_hop']}"].append(c)
    net.train()
    return {k: round(100 * float(np.mean(v)), 2) for k, v in sorted(by.items())}


g = torch.Generator(device="cpu").manual_seed(args.seed)
step, lr_base, history, t0, n_skipped = 0, 1e-4, [], time.time(), 0
net.train()
for epoch in range(args.epochs):
    if epoch in (10, 12):
        lr_base *= 0.2
    perm = torch.randperm(n_train, generator=g).to(dev)
    skipped_before = n_skipped
    loss_sum = torch.zeros((), device=dev)
    for b in range(steps_per_epoch):
        i = perm[b * bs:(b + 1) * bs]
        q_ix, s_ix, a_ix = (t[i] for t in data["train"])
        step += 1
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, lr_base)
        with torch.autocast(dev.type, enabled=amp):
            sb = scene_batch(s_ix)
            out = net(sb[0], sb[1], q_ix, *sb[2:])
        loss = F.cross_entropy(out.float(), a_ix, reduction="sum")
        if not torch.isfinite(loss):                                    # skip the batch, count it
            n_skipped += 1
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        loss_sum += loss.detach()
        if epoch == 0 and b == 200:
            per = (time.time() - t0) / 201
            print(f"  {per * 1000:.0f} ms/step → ~{per * steps_per_epoch * args.epochs / 3600:.1f} h for {args.epochs} epochs", flush=True)
    entry = {"epoch": epoch + 1, "loss": round(loss_sum.item() / (max(1, steps_per_epoch - (n_skipped - skipped_before)) * bs), 4),
             "lr": lr_at(step, lr_base), "elapsed_s": round(time.time() - t0), "skipped": n_skipped}
    diverged = not all(torch.isfinite(p).all() for p in net.parameters())
    if epoch % args.eval_every == 0 or epoch + 1 == args.epochs or diverged:
        entry["val"] = evaluate()
    history.append(entry)
    print(f"epoch {epoch + 1}: {entry}", flush=True)
    if diverged:                                                        # don't burn GPU hours on NaN weights
        print("weights are non-finite, stopping", flush=True)
        break

result = {"vis": args.vis, "compression": compression, "seed": args.seed, "epochs": args.epochs, "diverged": diverged, "amp": amp, "limit": args.limit,
          "final_val": history[-1]["val"], "history": history,
          "n_params": sum(p.numel() for p in net.parameters())}
os.makedirs(args.out, exist_ok=True)
path = f"{args.out}/mcan_{args.vis.replace('+', '_')}{f'_pca{args.pca}' if args.pca else ''}{f'_{args.pca_mode}' if args.pca and use_camobj else ''}_seed{args.seed}{'_smoke' if args.limit else ''}.json"
json.dump(result, open(path, "w"), indent=2)
print(f"FINAL val overall {result['final_val']['Overall']:.2f}  → {path}")
