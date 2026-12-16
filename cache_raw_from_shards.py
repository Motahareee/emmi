"""
Build the raw-sample cache (emma/data/coco_raw.py format) from locally
downloaded COCO webdataset shards — no HF streaming needed.

HF `datasets` streams clip-benchmark/wds_mscoco_captions shards in
LEXICOGRAPHIC order (0, 1, 10, 11, 12, 13, 2, ..., 9), so a stream offset maps
to a shard via the per-shard image counts below (read from the shards' last
member keys, s0000000..s0082782).

    python3 cache_raw_from_shards.py --shard-dir DIR --offset 77000 --n 5000
"""

import argparse
import os
import pickle
import tarfile

from emma.data.coco import CACHE_DIR

STREAM_ORDER = ["0", "1", "10", "11", "12", "13", "2", "3", "4", "5", "6", "7", "8", "9"]
SHARD_COUNT = {"0": 6079, "1": 6150, "2": 6090, "3": 6145, "4": 6166, "5": 6120,
               "6": 6128, "7": 6101, "8": 6200, "9": 6117, "10": 6098,
               "11": 6138, "12": 6107, "13": 3144}


def read_shard(path):
    """Yield {"jpg": bytes, "captions": [...]} in tar order (one per key)."""
    cur_key, cur = None, {}
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            if key != cur_key:
                if cur:
                    yield cur
                cur_key, cur = key, {}
            data = tf.extractfile(m).read()
            if ext == "jpg":
                cur["jpg"] = data
            elif ext == "txt":
                cur["txt"] = data.decode("utf-8")
    if cur:
        yield cur


def to_sample(item):
    # same filtering rule as coco._stream_samples
    captions = [c.strip() for c in item.get("txt", "").splitlines() if c.strip()]
    if captions and item.get("jpg") is not None:
        return {"jpg": item["jpg"], "captions": captions}
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    args = p.parse_args()

    start = 0
    results = []
    for shard in STREAM_ORDER:
        end = start + SHARD_COUNT[shard]
        if end > args.offset and start < args.offset + args.n:
            path = os.path.join(args.shard_dir, f"{shard}.tar")
            items = list(read_shard(path))
            assert len(items) == SHARD_COUNT[shard], (shard, len(items))
            for idx, item in enumerate(items, start=start):
                if idx >= args.offset and len(results) < args.n:
                    s = to_sample(item)
                    assert s is not None, f"sample {idx} would be filtered"
                    results.append(s)
            print(f"  {shard}.tar: stream [{start}, {end})")
        start = end

    assert len(results) == args.n, len(results)
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = os.path.join(CACHE_DIR, f"raw_samples_{args.offset}_{args.n}.pkl")
    with open(out, "wb") as f:
        pickle.dump(results, f)
    print(f"Wrote {len(results)} samples → {out}")


if __name__ == "__main__":
    main()
