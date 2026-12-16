"""
Raw (undecoded) COCO samples for the raw-offload baselines.

The training pipeline (`coco._stream_samples`) decodes every image and resizes
it to 224x224 before caching, so the original JPEG bytes — what an edge device
would actually transmit when offloading raw data — are lost.  This module
streams the SAME windows with image decoding disabled and caches the original
bytes, using the same filtering rule so sample i here is sample i there.

COCOMatchingDataset's pair construction is reused unchanged (see `build_pairs`)
so the raw baselines are scored on exactly the pairs EMMI is scored on.

Streaming needs internet: run `python3 eval_raw_offload.py --fetch-only` on a
login node first, compute nodes then load from CACHE_DIR.
"""

import io
import os
import pickle

from PIL import Image

from emma.data.coco import HF_DATASET, CACHE_DIR, N_TRAIN, N_VALID, COCOMatchingDataset

SPLIT_SEED = {"train": 0, "valid": 1, "test": 2}


def split_offset(split: str, n_train: int = N_TRAIN, n_valid: int = N_VALID) -> int:
    return {"train": 0, "valid": n_train, "test": n_train + n_valid}[split]


def stream_raw_samples(n: int, offset: int = 0) -> list[dict]:
    """
    Returns list of {"jpg": bytes (original JPEG), "captions": [str, ...]},
    index-aligned with coco._stream_samples(n, offset).
    """
    from datasets import load_dataset, Image as HFImage

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"raw_samples_{offset}_{n}.pkl")

    if os.path.exists(cache_file):
        print(f"  loading raw samples from cache ({cache_file})...")
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    print(f"  streaming {n} raw images from HuggingFace (offset={offset})...")
    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    ds = ds.cast_column("jpg", HFImage(decode=False))

    results = []
    for idx, item in enumerate(ds):
        if idx < offset:
            continue
        if len(results) >= n:
            break

        # same filtering rule as coco._stream_samples
        txt = item["txt"]
        if isinstance(txt, str):
            captions = [c.strip() for c in txt.splitlines() if c.strip()]
        else:
            captions = [str(txt).strip()]

        if captions and item["jpg"] is not None:
            results.append({"jpg": item["jpg"]["bytes"], "captions": captions})

    with open(cache_file, "wb") as f:
        pickle.dump(results, f)
    print(f"  cached to {cache_file}")

    return results


def decode(jpg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpg)).convert("RGB")


def build_pairs(raw: list[dict], split: str):
    """
    Reproduce COCOMatchingDataset's caption choice and (img, cap, label) pairs.
    Returns (pairs, captions) — identical to the dataset's .pairs / .captions
    for the same split seed.
    """
    stub = [{"image": None, "captions": s["captions"]} for s in raw]
    ds = COCOMatchingDataset(stub, seed=SPLIT_SEED[split],
                             processor=object(), tokenizer=object())
    return ds.pairs, ds.captions
