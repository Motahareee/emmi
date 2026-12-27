"""
NuScenes-QA step 1 — can a frozen-LLM server use the scene at all?

Same server design as EMMI on COCO (emma/server/pipeline.py): a trainable MLP maps
the edge representation to soft tokens, a frozen GPT-2 reads them followed by the
text, and a linear head on the last text token's hidden state gives the answer
(here 30-way instead of binary).

  --vis lidar : one soft token per object (first 100 CenterPoint objects, 512-d
                feature + standardized box[:7]); empty slots are masked out
  --vis none  : no soft tokens, question only

  --lora R    : add rank-R LoRA adapters to every GPT-2 attention/MLP projection.
                Backbone weights stay frozen; the adapters are server-side, like the
                projector (step 1 showed a fully frozen GPT-2 underfits this task).

Uncompressed upper bound and zero-byte floor for the EMMI rate-accuracy curve.
Step 0 (MCAN) gave 59.5 vs 55.2; this passes if lidar recovers most of that gap.

Reported number is the final epoch on val (NuScenes-QA has no test split, so no
model selection on it). Box standardization statistics come from train scenes only.

Usage (feature cache built by nqa_mcan.py --prep-only):
    python3 nqa_gpt2.py --data-dir DATA --cache-dir CACHE --vis lidar --seed 0
"""

import argparse
import json
import math
import os
import random
import resource
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nqa_pca import pca_roundtrip

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True)
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--answers", default="nqa_assets/answer_dict.json")
parser.add_argument("--vis", choices=["lidar", "none"], required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--llm", default="gpt2")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--pca", type=int, default=0, help="EMMI edge compression: D fp16 PCA coefficients per object")
parser.add_argument("--lora", type=int, default=0, help="LoRA rank on GPT-2 projections (0 = fully frozen)")
parser.add_argument("--grad-clip", type=float, default=1.0)
parser.add_argument("--eval-batch", type=int, default=256)
parser.add_argument("--limit", type=int, default=0, help="smoke test: first N cached scenes only")
parser.add_argument("--max-steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
parser.add_argument("--no-amp", action="store_true")
parser.add_argument("--out", default="results/nqa")
args = parser.parse_args()

N_OBJ, FEAT_DIM, BOX_DIM, MAX_Q_TOK = 100, 512, 7, 48
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda" and not args.no_amp

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)


# ── data ────────────────────────────────────────────────────────────────────

from transformers import AutoTokenizer, AutoModel

qa = {s: json.load(open(f"{args.data_dir}/NuScenes_{s}_questions.json"))["questions"] for s in ("train", "val")}
tokens = json.load(open(args.cache_dir + "/tokens.json"))
scene_ix = {t: i for i, t in enumerate(tokens)}
if args.limit:
    tokens = tokens[:args.limit]
    scene_ix = {t: i for i, t in enumerate(tokens)}
    qa = {s: [q for q in v if q["sample_token"] in scene_ix] for s, v in qa.items()}
ans2ix = json.load(open(args.answers))[0]

tok = AutoTokenizer.from_pretrained(args.llm)
tok.pad_token = tok.eos_token


def encode(split):
    enc = tok([f"Question: {q['question']} Answer:" for q in qa[split]], max_length=MAX_Q_TOK,
              padding="max_length", truncation=True, return_tensors="pt")
    s_ix = torch.tensor([scene_ix[q["sample_token"]] for q in qa[split]])
    a_ix = torch.tensor([ans2ix[str(q["answer"])] for q in qa[split]])
    return [t.to(dev) for t in (enc["input_ids"], enc["attention_mask"], s_ix, a_ix)]


data = {s: encode(s) for s in ("train", "val")}
compression = None
if args.vis == "lidar":
    feats = torch.from_numpy(np.load(args.cache_dir + "/feats.npy", mmap_mode="r")[:len(tokens)].copy()).to(dev)
    boxes = torch.from_numpy(np.load(args.cache_dir + "/boxes.npy")[:len(tokens)]).to(dev)
    if args.pca:                                                        # edge encode + server decode, in place
        compression = pca_roundtrip(feats, boxes, data["train"][2], args.pca)
        print("PCA edge compression:", compression)
    present = feats.abs().sum(-1) > 0                                   # [S, N_OBJ], as MCAN's make_mask
    train_scenes = torch.unique(data["train"][2])
    b = boxes[train_scenes][present[train_scenes]]                      # real objects in train scenes only
    box_mu, box_sd = b.mean(0), b.std(0).clamp_min(1e-6)
print(f"train {len(qa['train'])} / val {len(qa['val'])} questions, vis={args.vis}, llm={args.llm}, "
      f"device={dev}, amp={amp}")


# ── server: projector → frozen LLM → answer head ────────────────────────────

class LoRA(nn.Module):
    """Frozen GPT-2 Conv1D (y = x W + b, W: [in, out]) plus a trainable low-rank update x A B."""
    def __init__(self, base, r, alpha=None):
        super().__init__()
        d_in, d_out = base.weight.shape
        self.base, self.scale = base, (alpha or 2 * r) / r
        self.A = nn.Parameter(torch.randn(d_in, r) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(r, d_out))                     # starts as the frozen model

    def forward(self, x):
        return self.base(x) + (x @ self.A.to(x.dtype)) @ self.B.to(x.dtype) * self.scale


class Server(nn.Module):
    def __init__(self, n_ans):
        super().__init__()
        self.llm = AutoModel.from_pretrained(args.llm)          # no LM head: only hidden states are used
        for p in self.llm.parameters():
            p.requires_grad = False
        if args.lora:
            for blk in self.llm.h:
                blk.attn.c_attn, blk.attn.c_proj = LoRA(blk.attn.c_attn, args.lora), LoRA(blk.attn.c_proj, args.lora)
                blk.mlp.c_fc, blk.mlp.c_proj = LoRA(blk.mlp.c_fc, args.lora), LoRA(blk.mlp.c_proj, args.lora)
        d = self.llm.config.hidden_size
        self.proj = nn.Sequential(nn.Linear(FEAT_DIM + BOX_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_ans))   # GPT-2 hidden states have outlier dims

    def forward(self, ids, mask, s_ix):
        x = self.llm.get_input_embeddings()(ids)
        if args.vis == "lidar":
            obj = torch.cat([feats[s_ix].float(), (boxes[s_ix] - box_mu) / box_sd], -1)
            x = torch.cat([self.proj(obj), x], 1)
            mask = torch.cat([present[s_ix].to(mask.dtype), mask], 1)
        h = self.llm(inputs_embeds=x, attention_mask=mask).last_hidden_state
        last = mask.shape[1] - 1 - mask.flip(1).argmax(1)                # last real (question) token
        return self.head(h[torch.arange(len(h), device=h.device), last].float())


net = Server(len(ans2ix)).to(dev)
trainable = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
scaler = torch.amp.GradScaler(enabled=amp)
n_train, bs = len(qa["train"]), args.batch_size
steps_per_epoch = n_train // bs
if args.max_steps:
    steps_per_epoch = min(steps_per_epoch, args.max_steps)
total = steps_per_epoch * args.epochs
warm = max(1, total // 20)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


@torch.no_grad()
def evaluate():
    net.eval()
    ids, mask, s_ix, a_ix = data["val"]
    pred = []
    for b in range(0, len(ids), args.eval_batch):
        sl = slice(b, b + args.eval_batch)
        with torch.autocast(dev.type, enabled=amp):
            pred.append(net(ids[sl], mask[sl], s_ix[sl]).argmax(-1))
    correct = (torch.cat(pred) == a_ix).cpu().numpy()
    by = defaultdict(list)
    for c, q in zip(correct, qa["val"]):
        by["Overall"].append(c); by[q["template_type"]].append(c); by[f"{q['template_type']}_{q['num_hop']}"].append(c)
    net.train()
    return {k: round(100 * float(np.mean(v)), 2) for k, v in sorted(by.items())}


g = torch.Generator().manual_seed(args.seed)
history, t0 = [], time.time()
net.train(); net.llm.eval()                                             # frozen LLM: no dropout
for epoch in range(args.epochs):
    perm = torch.randperm(n_train, generator=g).to(dev)
    loss_sum = torch.zeros((), device=dev)
    for b in range(steps_per_epoch):
        ids, mask, s_ix, a_ix = (t[perm[b * bs:(b + 1) * bs]] for t in data["train"])
        with torch.autocast(dev.type, enabled=amp):
            out = net(ids, mask, s_ix)
        loss = F.cross_entropy(out.float(), a_ix)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        scaler.step(opt); scaler.update(); sched.step()
        loss_sum += loss.detach()
        if epoch == 0 and b == 200:
            per = (time.time() - t0) / 201
            print(f"  {per * 1000:.0f} ms/step → ~{per * total / 3600:.1f} h for {args.epochs} epochs", flush=True)
    entry = {"epoch": epoch + 1, "loss": round(loss_sum.item() / steps_per_epoch, 4),
             "elapsed_s": round(time.time() - t0), "val": evaluate(),
             "peak_mem_gb": round((torch.cuda.max_memory_allocated() if dev.type == "cuda"
                                   else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024) / 2**30, 2)}
    history.append(entry)
    print(f"epoch {epoch + 1}: {entry}", flush=True)

server_name = f"{args.llm}-lora{args.lora}" if args.lora else args.llm
result = {"compression": compression, "server": f"{args.llm} + LoRA r={args.lora}" if args.lora else f"frozen {args.llm}", "vis": args.vis, "seed": args.seed, "epochs": args.epochs,
          "lr": args.lr, "batch_size": bs, "amp": amp, "limit": args.limit,
          "final_val": history[-1]["val"], "history": history,
          "n_trainable": sum(p.numel() for p in trainable)}
os.makedirs(args.out, exist_ok=True)
path = f"{args.out}/{server_name}_{args.vis}{f'_pca{args.pca}' if args.pca else ''}_seed{args.seed}{'_smoke' if args.limit else ''}.json"
json.dump(result, open(path, "w"), indent=2)
print(f"FINAL val overall {result['final_val']['Overall']:.2f}  → {path}")
