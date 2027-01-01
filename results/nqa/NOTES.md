# NuScenes-QA experiment log: what went wrong and how it was fixed

References: MCAN-small LiDAR 59.5, question-only 55.2 (our step 0); edge payload uncompressed ≈ 95 KB/scene.

## Step 0 — MCAN-small reproduction (`nqa_step0.ipynb`, f45d5fa → a77cdba)

| Problem | Cause | Fix |
|---|---|---|
| CPU smoke test killed | MCAN at batch 128 exceeds the 8 GB sandbox | smoke tests use small batches; `python -u` so output isn't buffered |
| fp16 overflow in attention masking | `masked_fill(-1e9)` is out of fp16 range | scores masked and softmaxed in fp32 |
| Data download step never deleted the zip | `SystemExit("msg")` exits with code 1, so `&& rm` was skipped | print, then `SystemExit(0)` |
| No progress visible on Kaggle until a run finished | subprocess logs go to files | main cell prints the last log line of each job every 10 min |
| Seed 2 missing | 12 h Kaggle limit; 2 seeds × ~4 h per GPU pair + setup | reported 2 seeds (59.3 / 59.7, 55.2 / 55.3); output is kept on timeout |

Finding: question-only floor is 55.2, stronger than the paper's 53.4, so the scene adds only 4.3 points (mostly object +11, status +7; comparison gains nothing).

## Step 1 — frozen GPT-2 server (`nqa_step1.ipynb`, 7965fe8 → c366dbe)

| Problem | Cause | Fix |
|---|---|---|
| OOM in smoke test | causal-LM head computed 50K-vocab logits that were never used | `AutoModel` (hidden states only) |
| Eval OOM on CPU | eval batch 256 | `--eval-batch` |
| Question-only loss stuck ≈ 9.7 | GPT-2 last hidden states have huge outlier dimensions | LayerNorm before the answer head |
| **Result: 49.7 LiDAR / 46.7 question-only** | fully frozen GPT-2 underfits; even question-only is 8.5 points below MCAN | → step 1b. COCO had hidden this because that task is nearly solvable at the edge |

## Step 1b — GPT-2 + rank-16 LoRA (`nqa_step1b.ipynb`, 80bfc2a → 3109a9f)

Backbone weights stay frozen; LoRA adapters, projector and head are server-side and trainable. Added grad clipping 1.0.
Result: **58.1 LiDAR / 55.7 question-only** (+2.5 from the scene), still rising at epoch 5. The edge interface is unchanged, so the server is swappable (MCAN ↔ GPT-2+LoRA).

## Step 2 — PCA edge compression + MCAN (`nqa_step2_pca.ipynb`)

PCA fit on train scenes only, per object [512-d feature; standardized box], fp16 coefficients, decoded at the server.

| Version | Problem | Cause | Fix |
|---|---|---|---|
| v1 (6f8c369) | loss → NaN at epoch 7 (d=32) and 8 (d=8); weights NaN, final 1.5% (chance-level) | fp16 overflow under AMP (input scale ruled out: reconstructed features have the same magnitude as raw) | v2: custom LayerNorm and AttFlat pooling in fp32; skip and count non-finite batches; stop early if weights go NaN |
| v2 (0f9f8f1) | finished, but from epoch 8 non-finite batches skipped: d=8 up to 88% per epoch, d=32 ~5%; logged loss looked artificially low (0.106) | `q @ k` still multiplied in fp16 and cast afterwards, overflowing as weights grow; loss averaged over all steps incl. skipped | v3 (4f46f89): `q.float() @ k.float()`; loss averaged over non-skipped steps only |
| v3 (4f46f89, run in step 3) | MCAN PCA-8 crashed at the first step: `value cannot be converted to type c10::Half` in `masked_fill(-1e9)` | autocast recasts every matmul to fp16 even when its inputs are `.float()`, so v3's scores were fp16 again (v2's `(q @ k).float()` was at least fp32 for the mask). CPU smoke tests run without AMP, so they couldn't catch it | v4: q·k inside `torch.autocast(enabled=False)`; verified on CPU with bf16 autocast that scores are now fp32 (v3 code gives bf16) |
| v4 (81b8218, run in step 4) | none: 0 skipped batches over 13 epochs | | PCA-8 = 56.83 (v2's 57.19 is superseded; skipped batches had acted like early stopping on an overfitting model) |

v2 results (lower bound; clean through epoch 7 with identical numbers):

| Payload | Val | Scene gain kept |
|---|---|---|
| 95 KB (uncompressed) | 59.5 | 100% |
| 5.8 KB (PCA-32, 16×) | 57.7 | 59% |
| 1.4 KB (PCA-8, 65×) | 57.2 | 46% |
| 0 B (question only) | 55.2 | 0% |

## Step 3 — same edge latent, swapped server (`nqa_step3_swap.ipynb`)

PCA moved to `nqa_pca.py`, shared by both servers (MCAN CPU smoke result unchanged by the refactor: 39.33 before and after).
GPU 0: GPT-2 + LoRA on PCA-32 (vs 58.1 uncompressed / 55.7 question-only). GPU 1: MCAN PCA-8 v3 rerun.
PCA-32 MCAN is not rerun: only ~5% of batches skipped, val flat 57.8 (epoch 7, 0 skips) → 57.7 → 57.7.

Result: **GPT-2 + LoRA on PCA-32 = 57.63** (uncompressed 58.13, question-only 55.65) → keeps 80% of its scene gain
at 16× less data; no instability (GPT-2 script uses grad clipping and HF attention). MCAN PCA-8 crashed (v3 bug above).

## Step 4 — both servers on PCA-8 (`nqa_step4_pca8.ipynb`)

Clean run, no problems. Final grid (seed 0 except the MCAN uncompressed/question-only references, mean of 2 seeds):

| Server | ~95 KB | 5.8 KB (PCA-32) | 1.4 KB (PCA-8) | 0 B (question only) |
|---|---|---|---|---|
| MCAN-small | 59.5 | 57.7 (59%) | 56.8 (38%) | 55.2 |
| GPT-2 + LoRA | 58.1 | 57.6 (80%) | 57.0 (54%) | 55.7 |

(% = share of that server's scene gain kept.) At a fixed budget both servers land within 0.2 points of each other,
i.e. what the latent carries does not depend on which server reads it. Seed noise for MCAN is ~0.4 (59.3 vs 59.7),
so server-vs-server differences are within noise; compressed-vs-question-only gaps (1.2–2.5) are not.

## Step 5 — camera features for fusion (`nqa_camera_features.ipynb`)

Authors released LiDAR (CenterPoint) features only, so camera is encoded by us: CLIP ViT-B/32 (same edge encoder as
COCO) on the 6 keyframe cameras per sample, full view squashed to 224² (center crop would drop ~45% of a 16:9 frame).
Streams nuScenes "Keyframe blobs only" (10 parts, ~45 GB), no images on disk; resumable per part.
Checked here on the real metadata + head of part 1: 34,149 samples / 204,894 images (exactly 6 each), preprocessing
matches the HF CLIP processor (cosine 1.0), zero-shot "city street with cars" 0.94 vs cat/fruit/beach.
Gate before fusion+compression: paper's fusion gain is only +0.9 over LiDAR (60.4 vs 59.5); need ≥ ~1 to proceed.

## Step 5 result — fusion gate failed

| Edge input (MCAN) | Val | Train loss (ep 13) |
|---|---|---|
| question only | 55.2 | 0.97 |
| camera (6 CLIP tokens) | 54.7 (peak 56.0 at ep 4) | 0.22 |
| LiDAR | 59.5 | 0.47 |
| LiDAR + camera | 56.6 (peak 57.2 at ep 10) | 0.54 |

First attempt: the run found no camera features (Kaggle mounts datasets under /kaggle/input/datasets/<user>/<name>, deeper
than the glob) and failed only after the 13-min LiDAR cache build. Fix: os.walk over /kaggle/input + check in the first cell.

Camera hurts. Diagnosis: one global CLIP vector per camera is close to a unique scene fingerprint (34K scenes, ~13
questions each), so the model memorises scene→answer instead of reading the scene: camera-only train loss collapses to
0.22 while val falls after epoch 4, ending below question-only. With LiDAR it still costs 2.9 points. The paper's +0.9
fusion gain came from object-level features of a 3D fusion detector (MSMDFusion), not global image embeddings.
Decision: no fusion+compression study on NuScenes-QA with these features (would need object-level camera features:
project 3D boxes into the images and pool CLIP patch tokens).

## Step 6 — per-object camera features (`nqa_camobj_features.ipynb`, `nqa_step6_camobj_gate.ipynb`)

Fix for step 5: tie camera to objects instead of the scene. Each CenterPoint object's 3D box is projected into the
6 cameras; the crop from the camera where it is largest is encoded with CLIP ViT-B/32. Slot = [LiDAR 512; camera 512; box].
Box convention verified against nuScenes GT (147 matched boxes): LiDAR frame, [x, y, z_bottom, l, w, h, yaw];
median BEV 0.15 m, z +0.07 m (z-as-centre would be −1.34 m), yaw 1.4°. Overlays drawn on real images match.
99.98% of objects fall in some camera. Crops checked visually: many low-confidence duplicates the detector labels
`traffic_cone` are pedestrians in the image, i.e. camera can correct the detector's class confusion.
Gate: LiDAR + object camera vs LiDAR only, same code (v4), both on the same notebook.

Mix-up: the gate notebook was run before the extraction; its first-cell check stopped it in 9 s (no `nqa-camobj` yet).
Extraction (T4, 2 h 21 min): geometry 3,086,672/3,087,238 objects in a camera (100.0%); all 10 archives streamed
(~800 s each, ~20K images); every visible object encoded, 566 stay zero. Output → dataset `nqa-camobj`.
(Kaggle's dataset search hides private datasets: use *Add Input → Your Datasets*. The JSON preview shows only 2,844
of the 34,117 tokens; that is preview truncation, the file size matches.)

## Step 6 result — gate passed

| Edge input (uncompressed) | Val (final) | ep 4 / 7 / 10 |
|---|---|---|
| LiDAR + object camera | **60.39** | 59.1 / 60.2 / 59.8 |
| LiDAR (same run) | 59.20 | 58.1 / 59.5 / 59.6 |

+1.2 (paper's detector-level fusion: +0.9), ahead at every eval, 0 skipped batches. Largest gains on status
(+2.6: moving/parked/standing is visible in the image) and object (+1.5: the camera fixes class confusions).
Caveat: one seed; MCAN seed noise ~0.4, so the gain is ~3× noise but not yet a two-seed result.

## Lessons

- Check the edge-only / question-only floor first: it decides whether the task can show anything (COCO couldn't).
- Mixed precision: every reduction or matmul whose output can grow (q·k, std, pooled sums) belongs in fp32 on T4 fp16; log skipped steps so silent degradation is visible.
- A CPU smoke test without AMP does not test the AMP path: check dtypes under CPU bf16 autocast instead.
- Report final-epoch val (no test split), so a run that degrades late can't be rescued by model selection: fix the run instead.
