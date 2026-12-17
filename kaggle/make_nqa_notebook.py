"""
Builds kaggle/nqa_step0.ipynb — a self-contained Kaggle notebook (GPU T4 x2, Internet on)
that downloads NuScenes-QA from the authors' Google Drive, embeds nqa_mcan.py and its
assets, and trains question-only and LiDAR MCAN-small side by side, one per GPU.

    python3 kaggle/make_nqa_notebook.py
"""

import base64
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
script = open(f"{ROOT}/nqa_mcan.py").read()
answers = open(f"{ROOT}/nqa_assets/answer_dict.json").read()
glove_b64 = base64.b64encode(open(f"{ROOT}/nqa_assets/glove_vocab.npz", "rb").read()).decode()


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


cells = [
    md("# NuScenes-QA step 0: question-only vs. LiDAR (MCAN-small)\n\n"
       "Settings: **Accelerator = GPU T4 x2**, **Internet = on**. Then *Save Version → Save & Run All*.\n\n"
       "First run: downloads from the authors' Google Drive and saves the prepared data to the output folder "
       "`nqa_data/`. Turn that output into a Kaggle dataset (*New Dataset*) and attach it to later sessions: "
       "the notebook then finds it under `/kaggle/input` and skips the download.\n\n"
       "Reproduces the published baselines (question-only 53.4, CenterPoint LiDAR 59.5 on val) over seeds 0/1/2. "
       "Each run writes `results/nqa/mcan_<vis>_seed<k>.json` to the output as soon as it finishes, "
       "so a session that times out keeps the finished runs. Edit `SEEDS` to split seeds across sessions."),
    code("SEEDS = [0, 1, 2]\n"
         "import glob, os\n"
         "attached = glob.glob('/kaggle/input/*/tokens.json') + glob.glob('/kaggle/input/*/*/tokens.json')\n"
         "DATA = CACHE = os.path.dirname(attached[0]) if attached else '/kaggle/working/nqa_data'\n"
         "print('data:', DATA, '(attached dataset)' if attached else '(will download)')\n"
         "!nvidia-smi -L\n"
         "!pip -q install gdown\n"
         "!mkdir -p $DATA nqa_assets results/nqa logs"),
    code("%%writefile nqa_mcan.py\n" + script),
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
    code("# question-only on GPU 1 and LiDAR on GPU 0, in parallel, one seed at a time\n"
         "import subprocess\n"
         "for seed in SEEDS:\n"
         "    procs = []\n"
         "    for gpu, vis in ((0, 'lidar'), (1, 'none')):\n"
         "        log = open(f'logs/{vis}_seed{seed}.log', 'w')\n"
         "        procs.append(subprocess.Popen(\n"
         "            ['python3', '-u', 'nqa_mcan.py', '--data-dir', DATA, '--cache-dir', CACHE,\n"
         "             '--vis', vis, '--seed', str(seed), '--out', 'results/nqa'],\n"
         "            stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}))\n"
         "    for p in procs:\n"
         "        p.wait()\n"
         "    !tail -n 3 logs/*_seed{seed}.log"),
    code("import glob, json, numpy as np\n"
         "rows = {}\n"
         "for f in sorted(glob.glob('results/nqa/mcan_*_seed*.json')):\n"
         "    r = json.load(open(f)); rows.setdefault(r['vis'], []).append(r['final_val'])\n"
         "for vis, runs in rows.items():\n"
         "    print(f\"{vis:6s} n={len(runs)}\")\n"
         "    for k in runs[0]:\n"
         "        v = [x[k] for x in runs]\n"
         "        print(f\"   {k:14s} {np.mean(v):6.2f} ± {np.std(v):.2f}\")"),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(f"{ROOT}/kaggle/nqa_step0.ipynb", "w"), indent=1)
print("wrote kaggle/nqa_step0.ipynb")
