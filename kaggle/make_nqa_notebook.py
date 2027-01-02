"""
Builds the self-contained Kaggle notebooks (GPU T4 x2, Internet on). Each downloads
NuScenes-QA from the authors' Google Drive, embeds the scripts and assets, and trains
question-only and LiDAR side by side, one per GPU:

  kaggle/nqa_step0.ipynb  MCAN-small (reproduction of the published baselines)
  kaggle/nqa_step1.ipynb  frozen GPT-2 server (EMMI's server design)

    python3 kaggle/make_nqa_notebook.py
"""

import base64
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
answers = open(f"{ROOT}/nqa_assets/answer_dict.json").read()
glove_b64 = base64.b64encode(open(f"{ROOT}/nqa_assets/glove_vocab.npz", "rb").read()).decode()


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


SETUP_MD = ("Settings: **Accelerator = GPU T4 x2**, **Internet = on**. Then *Save Version → Save & Run All*.\n\n"
            "First run: downloads from the authors' Google Drive and saves the prepared data to the output folder "
            "`nqa_data/`. Turn that output into a Kaggle dataset (*New Dataset*) and attach it to later sessions: "
            "the notebook then finds it under `/kaggle/input` and skips the download.\n\n")


def notebook(title, about, scripts, runner, seeds, extra=(), tag=None, needs=None,
             jobs=(('lidar', ('--vis', 'lidar')), ('none', ('--vis', 'none')))):
    """runner: training script; the two jobs (label, args[, script]) run one per GPU, in parallel, for each
    seed. A job's own script overrides runner (e.g. MCAN on one GPU, GPT-2 on the other)."""
    stem = tag or runner[:-3]
    cells = [
        md(f"# {title}\n\n" + SETUP_MD + about +
           f" Each run writes its JSON to `results/nqa/` as soon as it finishes, so a session that times out "
           f"keeps the finished runs. Edit `SEEDS` to split seeds across sessions."),
        code(f"SEEDS = {seeds}\n"
             "import glob, os\n"
             "attached = glob.glob('/kaggle/input/*/tokens.json') + glob.glob('/kaggle/input/*/*/tokens.json')\n"
             "DATA = CACHE = os.path.dirname(attached[0]) if attached else '/kaggle/working/nqa_data'\n"
             "print('data:', DATA, '(attached dataset)' if attached else '(will download)')\n"
             "!nvidia-smi -L\n"
             + ("# fail fast: the attached features must be there before anything is downloaded\n"
                f"cam = [r for r, _, fs in os.walk('/kaggle/input', followlinks=True) if '{needs[0]}' in fs]\n"
                "!find /kaggle/input -maxdepth 4 | head -30\n"
                f"assert cam, '{needs[0]} not found: Add Input → Your Datasets → {needs[1]}, then rerun'\n"
                "print('attached features:', cam[0])\n" if needs else "") +
             "!pip -q install gdown\n"
             "!mkdir -p $DATA nqa_assets results/nqa logs"),
        *[code(f"%%writefile {name}\n" + open(f"{ROOT}/{name}").read()) for name in scripts],
        code("%%writefile nqa_assets/answer_dict.json\n" + answers),
        code("import base64\n"
             f"open('nqa_assets/glove_vocab.npz', 'wb').write(base64.b64decode('{glove_b64}'))"),
        code("# authors' Google Drive (github.com/qiantianwen/NuScenes-QA); sizes checked after download\n"
             "import os, gdown\n"
             "FILES = {'features.zip': ('1TNsK6cpQ4pd9fH1s7WFxTSXilrT2uNYb', 5_910_073_312),\n"
             "         'NuScenes_train_questions.json': ('1U9WQTwv5v-8zxDw9l6Gl5qcX2VdIqszk', 115_766_817),\n"
             "         'NuScenes_val_questions.json': ('1a_qWJzKA3R-QOY4lrWcBdEA8ck_yLl9p', 25_432_339)}\n"
             "for name, (fid, size) in ({} if attached else FILES).items():\n"
             "    path = f'{DATA}/{name}'\n"
             "    if not os.path.exists(path) or os.path.getsize(path) != size:\n"
             "        gdown.download(id=fid, output=path, quiet=True)\n"
             "    assert os.path.getsize(path) == size, f'{name}: got {os.path.getsize(path)} B, expected {size} B'\n"
             "    print('ok', name)"),
        code("# builds feats.npy / boxes.npy / tokens.json next to the question files, then drops the zip\n"
             "if not attached:\n"
             "    !python3 -u nqa_mcan.py --data-dir $DATA --cache-dir $CACHE --prep-only && rm -f $DATA/features.zip"),
        code(f"# {jobs[0][0]} on GPU 0 and {jobs[1][0]} on GPU 1, in parallel, one seed at a time\n"
             f"JOBS = {[(j[0], j[2] if len(j) > 2 else runner, list(j[1]) + list(extra)) for j in jobs]}\n"
             "import subprocess, time\n"
             "for seed in SEEDS:\n"
             "    procs = []\n"
             "    for gpu, (label, script, job_args) in enumerate(JOBS):\n"
             f"        log = open(f'logs/{stem}_{{label}}_seed{{seed}}.log', 'w')\n"
             "        procs.append(subprocess.Popen(\n"
             "            ['python3', '-u', script, '--data-dir', DATA, '--cache-dir', CACHE,\n"
             "             '--seed', str(seed), '--out', 'results/nqa', *job_args],\n"
             "            stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}))\n"
             "    while any(p.poll() is None for p in procs):      # progress into the main log every 10 min\n"
             "        time.sleep(600)\n"
             "        for label, *_ in JOBS:\n"
             f"            lines = open(f'logs/{stem}_{{label}}_seed{{seed}}.log').read().splitlines()\n"
             "            print(time.strftime('%H:%M'), label, seed, '|', (lines[-1] if lines else '')[:300], flush=True)\n"
             f"    !tail -n 3 logs/{stem}_*_seed{{seed}}.log"),
        code("import glob, json, numpy as np\n"
             "rows = {}\n"
             "for f in sorted(glob.glob('results/nqa/*_seed*.json')):\n"
             "    r = json.load(open(f)); c = r.get('compression') or {}\n"
             "    key = (r.get('server', 'mcan'), r['vis'] + (f\" pca{c['d']} ({c['payload_bytes']} B)\" if c else '') + (f\" {c['mode']}\" if 'mode' in c else ''))\n"
             "    rows.setdefault(key, []).append(r['final_val'])\n"
             "for (server, vis), runs in rows.items():\n"
             "    print(f\"{server} / {vis}  n={len(runs)}\")\n"
             "    for k in runs[0]:\n"
             "        v = [x[k] for x in runs]\n"
             "        print(f\"   {k:14s} {np.mean(v):6.2f} ± {np.std(v):.2f}\")"),
    ]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


NOTEBOOKS = {
    "nqa_step0.ipynb": notebook(
        "NuScenes-QA step 0: question-only vs. LiDAR (MCAN-small)",
        "Reproduces the published baselines (question-only 53.4, CenterPoint LiDAR 59.5 on val) over seeds 0/1/2.",
        ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0, 1, 2]),
    "nqa_step1.ipynb": notebook(
        "NuScenes-QA step 1: frozen GPT-2 server, question-only vs. LiDAR",
        "EMMI's server design (trainable projector → frozen GPT-2 → answer head) on the uncompressed object set "
        "and on the question alone. Passes if LiDAR recovers most of step 0's gap (MCAN: 59.5 vs 55.2). "
        "About 5–6 h for the LiDAR run on a T4.",
        ["nqa_pca.py", "nqa_mcan.py", "nqa_gpt2.py"], "nqa_gpt2.py", [0]),
    "nqa_step1b.ipynb": notebook(
        "NuScenes-QA step 1b: GPT-2 + LoRA server, question-only vs. LiDAR",
        "Step 1 with rank-16 LoRA adapters on GPT-2 (backbone weights frozen). Step 1's fully frozen GPT-2 "
        "underfit (LiDAR 49.7 / question-only 46.7 vs MCAN 59.5 / 55.2). Passes if LiDAR reaches ~58.5 and "
        "question-only ~55. About 5–6 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py", "nqa_gpt2.py"], "nqa_gpt2.py", [0], extra=("--lora", "16"), tag="nqa_gpt2_lora16"),
    "nqa_step2_pca.ipynb": notebook(
        "NuScenes-QA step 2: PCA edge compression, MCAN server",
        "Each detected object (512-d feature + 7-d box) is compressed at the edge to D fp16 PCA coefficients "
        "(fit on train scenes only), decoded at the server, and fed to MCAN-small exactly as in step 0. "
        "D = 8 (~1.5 KB per scene) and D = 32 (~5.8 KB) vs. ~95 KB uncompressed. "
        "References from step 0: LiDAR 59.5, question-only 55.2. About 4 h on a T4. "
        "v2: LayerNorm and AttFlat pooling in fp32 (v1 diverged to NaN under fp16 AMP at epochs 7-8), "
        "non-finite batches skipped and counted, early stop if weights go non-finite. "
        "v3: attention q·k in fp32 (v2 still skipped up to 88% of batches per epoch after epoch 8).",
        ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0], tag="nqa_mcan_pca",
        jobs=(("pca8", ("--vis", "lidar", "--pca", "8")), ("pca32", ("--vis", "lidar", "--pca", "32")))),
    "nqa_step3_swap.ipynb": notebook(
        "NuScenes-QA step 3: same edge latent, swapped server",
        "GPU 0: GPT-2 + rank-16 LoRA server on the PCA-32 latent (~5.8 KB per scene), the same edge output step 2 "
        "fed to MCAN (57.7). References: GPT-2 + LoRA uncompressed 58.1, question-only 55.7 (step 1b). "
        "GPU 1: clean rerun of MCAN on PCA-8 (~1.4 KB) with fp32 attention scores; step 2 v2 skipped up to 88% of "
        "batches per epoch under fp16. About 5-6 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py", "nqa_gpt2.py"], "nqa_gpt2.py", [0], tag="nqa_swap",
        jobs=(("gpt2lora_pca32", ("--vis", "lidar", "--pca", "32", "--lora", "16")),
              ("mcan_pca8", ("--vis", "lidar", "--pca", "8"), "nqa_mcan.py"))),
    "nqa_step4_pca8.ipynb": notebook(
        "NuScenes-QA step 4: both servers on the PCA-8 latent",
        "Completes the servers × budgets grid at ~1.4 KB per scene. GPU 0: MCAN-small, v4 (attention q·k outside "
        "autocast; v3 crashed, v2 skipped up to 88% of batches). GPU 1: GPT-2 + rank-16 LoRA. Step 3 gave GPT-2 + "
        "LoRA 57.6 on PCA-32 (uncompressed 58.1, question-only 55.7). About 6 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py", "nqa_gpt2.py"], "nqa_gpt2.py", [0], tag="nqa_pca8",
        jobs=(("mcan_pca8", ("--vis", "lidar", "--pca", "8"), "nqa_mcan.py"),
              ("gpt2lora_pca8", ("--vis", "lidar", "--pca", "8", "--lora", "16")))),
    "nqa_step5_fusion_gate.ipynb": notebook(
        "NuScenes-QA step 5: does camera add to LiDAR? (fusion gate, MCAN-small)",
        "**Attach the `nqa-camera` dataset** (*Add Input → Your Datasets*) before running. "
        "GPU 0: camera only (6 CLIP embeddings per scene). GPU 1: LiDAR objects + camera tokens. "
        "References (step 0): LiDAR 59.5, question-only 55.2; paper: camera 57.9, fused 60.4. "
        "Fusion + compression experiments go ahead only if LiDAR + camera beats LiDAR by ≥ ~1 point. About 4.5 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0], tag="nqa_fusion_gate", needs=("cam_feats.npy", "nqa-camera"),
        jobs=(("camera", ("--vis", "camera")), ("lidar_camera", ("--vis", "lidar+camera")))),
    "nqa_step6_camobj_gate.ipynb": notebook(
        "NuScenes-QA step 6: per-object camera + LiDAR fusion gate (MCAN-small)",
        "**Attach the `nqa-camobj` dataset** (*Add Input → Your Datasets*) before running. "
        "GPU 0: each object slot = [LiDAR feature; CLIP feature of the same object's camera crop]. "
        "GPU 1: LiDAR only, same code, as the reference. Step 5's global camera tokens hurt (56.6 vs 59.5); "
        "the paper's object-level fusion gives +0.9. Fusion + compression goes ahead if GPU 0 beats GPU 1 by ≥ ~1. "
        "About 4.5 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0], tag="nqa_camobj_gate", needs=("cam_obj_feats.npy", "nqa-camobj"),
        jobs=(("lidar_camobj", ("--vis", "lidar+camobj")), ("lidar", ("--vis", "lidar")))),
    "nqa_step7_fused_pca.ipynb": notebook(
        "NuScenes-QA step 7: fusion + compression, fuse-then-compress vs compress-each (MCAN-small)",
        "**Attach the `nqa-camobj` dataset** (*Add Input → Your Datasets*) before running. "
        "Both GPUs send the same 32 fp16 coefficients per object (~5.8 KB per scene) from LiDAR + object camera. "
        "GPU 0: joint PCA over [LiDAR; camera; box] (EMMI: fuse, then compress). GPU 1: separate PCA, 16 per modality. "
        "References: LiDAR-only PCA-32 57.7 (same bytes), LiDAR + camera uncompressed 60.4 (~190 KB), "
        "LiDAR uncompressed 59.2–59.5, question-only 55.2. About 4.5 h on a T4.",
        ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0], tag="nqa_fused_pca", needs=("cam_obj_feats.npy", "nqa-camobj"),
        jobs=(("joint32", ("--vis", "lidar+camobj", "--pca", "32", "--pca-mode", "joint")),
              ("separate32", ("--vis", "lidar+camobj", "--pca", "32", "--pca-mode", "separate")))),
}


def camera_notebook():
    """One-off: CLIP camera features from nuScenes keyframes, streamed (your own signed download links)."""
    cells = [
        md("# NuScenes-QA camera features (CLIP ViT-B/32), one-off\n\n"
           "Settings: **Accelerator = GPU T4 x2** (one GPU is used), **Internet = on**.\n\n"
           "1. Requires a nuScenes account with the Terms of Use accepted (nuscenes.org). Downloads the Trainval "
           "metadata (0.43 GB) and the 10 *Keyframe blobs only* parts (~42 GB), the same files as the website's links.\n"
           "2. When it finishes, turn the output folder `nqa_camera/` into a Kaggle dataset "
           "(*Output → New Dataset*) named `nqa-camera`; later notebooks attach it.\n\n"
           "Images are never written to disk: each archive is streamed, keyframe camera JPEGs are encoded and dropped."),
        code("BASE = 'https://d36yt3mvayqw5m.cloudfront.net/public/v1.0'   # nuScenes Trainval download links\n"
             "META_URL = f'{BASE}/v1.0-trainval_meta.tgz'\n"
             "BLOB_URLS = [f'{BASE}/v1.0-trainval{i:02d}_keyframes.tgz' for i in range(1, 11)]\n"
             "open('urls.txt', 'w').write('\\n'.join(BLOB_URLS))\n"
             "!nvidia-smi -L\n!mkdir -p meta nqa_camera"),
        code("%%writefile nqa_camera.py\n" + open(f"{ROOT}/nqa_camera.py").read()),
        code("# only sample_data.json is needed from the metadata archive\n"
             "import tarfile, urllib.request, shutil\n"
             "with urllib.request.urlopen(META_URL) as r, tarfile.open(fileobj=r, mode='r|*') as t:\n"
             "    for m in t:\n"
             "        if m.name.endswith('sample_data.json'):\n"
             "            shutil.copyfileobj(t.extractfile(m), open('meta/sample_data.json', 'wb')); break\n"
             "print('ok meta')"),
        code("!python3 -u nqa_camera.py --meta meta --urls urls.txt --out nqa_camera"),
    ]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


NOTEBOOKS["nqa_camera_features.ipynb"] = camera_notebook()


def camobj_notebook(train=None):
    """One-off: CLIP features of each CenterPoint object's crop in the camera that sees it best. With train (a
    notebook() whose jobs read --camobj nqa_camobj), its training and summary cells run in the same session."""
    cells = [
        md("# NuScenes-QA object-level camera features (CLIP ViT-B/32 on 3D-box crops), one-off\n\n"
           "Settings: **Accelerator = GPU T4 x2** (one GPU is used), **Internet = on**. Needs a nuScenes account "
           "with the Terms of Use accepted.\n\n"
           "Builds the NuScenes-QA feature cache (same objects and order as training), projects every object's 3D box "
           "into the 6 keyframe cameras, and encodes its crop. When it finishes, turn the output folder `nqa_camobj/` "
           "into a Kaggle dataset named `nqa-camobj` (*Output → New Dataset*). About 1–1.5 h."),
        code("BASE = 'https://d36yt3mvayqw5m.cloudfront.net/public/v1.0'   # nuScenes Trainval download links\n"
             "META_URL = f'{BASE}/v1.0-trainval_meta.tgz'\n"
             "BLOB_URLS = [f'{BASE}/v1.0-trainval{i:02d}_keyframes.tgz' for i in range(1, 11)]\n"
             "open('urls.txt', 'w').write('\\n'.join(BLOB_URLS))\n"
             "DATA = CACHE = '/tmp/nqa_data'      # outside /kaggle/working: only the camera features are output\n"
             + ("SEEDS = [0]\n" if train else "") +
             "!nvidia-smi -L\n!pip -q install gdown\n!mkdir -p $DATA meta nqa_assets nqa_camobj results/nqa logs"),
        *[code(f"%%writefile {name}\n" + open(f"{ROOT}/{name}").read()) for name in ("nqa_pca.py", "nqa_mcan.py", "nqa_camobj.py")],
        code("%%writefile nqa_assets/answer_dict.json\n" + answers),
        code("import base64\n"
             f"open('nqa_assets/glove_vocab.npz', 'wb').write(base64.b64decode('{glove_b64}'))"),
        code("import os, gdown\n"
             "FILES = {'features.zip': ('1TNsK6cpQ4pd9fH1s7WFxTSXilrT2uNYb', 5_910_073_312),\n"
             "         'NuScenes_train_questions.json': ('1U9WQTwv5v-8zxDw9l6Gl5qcX2VdIqszk', 115_766_817),\n"
             "         'NuScenes_val_questions.json': ('1a_qWJzKA3R-QOY4lrWcBdEA8ck_yLl9p', 25_432_339)}\n"
             "for name, (fid, size) in FILES.items():\n"
             "    path = f'{DATA}/{name}'\n"
             "    if not os.path.exists(path) or os.path.getsize(path) != size:\n"
             "        gdown.download(id=fid, output=path, quiet=True)\n"
             "    assert os.path.getsize(path) == size, f'{name}: got {os.path.getsize(path)} B, expected {size} B'\n"
             "    print('ok', name)\n"
             "!python3 -u nqa_mcan.py --data-dir $DATA --cache-dir $CACHE --prep-only && rm -f $DATA/features.zip"),
        code("# calibration and poses from the metadata archive\n"
             "import tarfile, urllib.request, shutil\n"
             "want = {'sample_data.json', 'ego_pose.json', 'calibrated_sensor.json'}\n"
             "with urllib.request.urlopen(META_URL) as r, tarfile.open(fileobj=r, mode='r|*') as t:\n"
             "    for m in t:\n"
             "        if m.name.split('/')[-1] in want:\n"
             "            shutil.copyfileobj(t.extractfile(m), open('meta/' + m.name.split('/')[-1], 'wb'))\n"
             "print('ok meta:', sorted(os.listdir('meta')))"),
        code("!python3 -u nqa_camobj.py --cache-dir $CACHE --meta meta --urls urls.txt --out nqa_camobj"),
        *(train["cells"][-2:] if train else []),
    ]
    if train:
        cells[0] = md(train["cells"][0]["source"].split("\n")[0] + " (extraction + training in one session)\n\n"
                      "Settings: **Accelerator = GPU T4 x2**, **Internet = on**, **no inputs attached**. Then "
                      "*Save Version → Save & Run All*. About 7 h: object camera features (~2.3 h, one GPU), then the "
                      "two training runs (~4.5 h, one per GPU). The output keeps `nqa_camobj/`: make it a dataset "
                      "`nqa-camobj` afterwards so later notebooks can skip the extraction.")
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


NOTEBOOKS["nqa_camobj_features.ipynb"] = camobj_notebook()
NOTEBOOKS["nqa_step7_extract_and_fused_pca.ipynb"] = camobj_notebook(train=notebook(
    "NuScenes-QA step 7: fusion + compression, fuse-then-compress vs compress-each (MCAN-small)", "",
    ["nqa_pca.py", "nqa_mcan.py"], "nqa_mcan.py", [0], tag="nqa_fused_pca", extra=("--camobj", "nqa_camobj"),
    jobs=(("joint32", ("--vis", "lidar+camobj", "--pca", "32", "--pca-mode", "joint")),
          ("separate32", ("--vis", "lidar+camobj", "--pca", "32", "--pca-mode", "separate")))))
for name, nb in NOTEBOOKS.items():
    json.dump(nb, open(f"{ROOT}/kaggle/{name}", "w"), indent=1)
    print("wrote kaggle/" + name)
