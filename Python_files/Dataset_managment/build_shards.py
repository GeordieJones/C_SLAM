"""
Build RGB 120x160 depth training shards from NYU Depth V2, DIODE and Virtual KITTI 2.

Each shard is a self-contained .bin in the format the C trainer reads:
    header  '>5I'  magic=2060, num_samples, channels=3, height=120, width=160
    X block num_samples * [3,120,160] float32  (RGB in [0,1])
    Y block num_samples * [120,160]   float32  (inverse depth, 1/metres; 0 = no depth)

The datasets are too big to train on in one file in reasonable time, so
train_sharded.sh builds one shard, trains on it, deletes it, and moves on.
Every shard contains all NYU + DIODE training frames (the indoor data that matters
most for the robot) plus a different slice of vKITTI.

A fixed test set (never in any shard) is written with --test.

Usage (from this directory):
    python build_shards.py --shard 0 --num-shards 4 --out ../filtered_data/shard_000.bin
    python build_shards.py --test --out ../filtered_data/depth_test_set.bin
"""
import argparse
import os
import struct
import tempfile

import cv2
import h5py
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw_data")
NYU_MAT = os.path.join(RAW, "nyu_depth", "nyu_depth_v2_labeled.mat")
DIODE_DIR = os.path.join(RAW, "diode", "val")
VKITTI_RGB = os.path.join(RAW, "vkitti", "rgb")
VKITTI_DEPTH = os.path.join(RAW, "vkitti", "depth")

H, W = 120, 160
MAGIC = 2060
SEED = 0

NYU_TEST = 145          # held-out NYU frames
DIODE_TEST_FRAC = 0.1   # held-out DIODE fraction
VKITTI_TEST = 150       # held-out vKITTI frames


# ---------------------------------------------------------------- listings
def nyu_indices():
    with h5py.File(NYU_MAT, "r") as f:
        n = f["images"].shape[0]
    idx = np.random.RandomState(SEED).permutation(n)
    return idx[:-NYU_TEST], idx[-NYU_TEST:]


def diode_items():
    items = []
    for root, _, files in os.walk(DIODE_DIR):
        for name in files:
            if name.endswith(".png"):
                base = os.path.join(root, name[:-4])
                if os.path.exists(base + "_depth.npy") and os.path.exists(base + "_depth_mask.npy"):
                    items.append(base)
    items.sort()
    order = np.random.RandomState(SEED).permutation(len(items))
    items = [items[i] for i in order]
    n_test = int(len(items) * DIODE_TEST_FRAC)
    return items[:-n_test], items[-n_test:]


def vkitti_items():
    items = []
    for root, _, files in os.walk(VKITTI_DEPTH):
        for name in files:
            if name.startswith("depth_") and name.endswith(".png"):
                depth_path = os.path.join(root, name)
                rel = os.path.relpath(depth_path, VKITTI_DEPTH).replace("/depth/", "/rgb/")
                d, fn = os.path.split(rel)
                rgb_path = os.path.join(VKITTI_RGB, d, fn.replace("depth_", "rgb_").replace(".png", ".jpg"))
                if os.path.exists(rgb_path):
                    items.append((rgb_path, depth_path))
    items.sort()
    order = np.random.RandomState(SEED).permutation(len(items))
    items = [items[i] for i in order]
    return items[VKITTI_TEST:], items[:VKITTI_TEST]


# ---------------------------------------------------------------- loaders
def to_sample(rgb_uint8, depth_m, valid):
    """rgb (h,w,3) uint8 RGB, depth (h,w) metres, valid (h,w) bool -> X [3,H,W], Y [H,W]."""
    x = cv2.resize(rgb_uint8, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inv = np.where(valid & (depth_m > 0), 1.0 / np.maximum(depth_m, 1e-6), 0.0).astype(np.float32)
    y = cv2.resize(inv, (W, H), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(x.transpose(2, 0, 1)), y


def crop_4_3(img, x0):
    """Crop a 4:3 window (full height) starting at column x0, so wide frames aren't squashed."""
    h = img.shape[0]
    w = h * 4 // 3
    return img[:, x0:x0 + w]


class Sources:
    def __init__(self):
        self.nyu = h5py.File(NYU_MAT, "r")

    def nyu_sample(self, i):
        img = self.nyu["images"][i].transpose(2, 1, 0)           # (480,640,3) RGB uint8
        depth = self.nyu["depths"][i].transpose(1, 0)            # (480,640) metres
        return to_sample(img, depth, depth > 0)

    @staticmethod
    def diode_sample(base):
        img = cv2.cvtColor(cv2.imread(base + ".png"), cv2.COLOR_BGR2RGB)  # 768x1024, already 4:3
        depth = np.load(base + "_depth.npy").squeeze()
        mask = np.load(base + "_depth_mask.npy").squeeze() > 0
        return to_sample(img, depth, mask)

    @staticmethod
    def vkitti_sample(rgb_path, depth_path, crop_seed):
        img = cv2.imread(rgb_path)
        dep = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if img is None or dep is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        w_crop = img.shape[0] * 4 // 3
        x0 = np.random.RandomState(crop_seed).randint(0, img.shape[1] - w_crop + 1)
        img = crop_4_3(img, x0)
        dep = crop_4_3(dep, x0).astype(np.float32) / 100.0      # cm -> m; 655.35 m = sky
        return to_sample(img, dep, dep > 0)


# ---------------------------------------------------------------- writer
def write_bin(out_path, jobs, src, desc):
    """jobs: list of (kind, payload). Streams X to out_path and Y to a temp file, then appends Y."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    count = 0
    tmp_fd, tmp_y = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out_path)), suffix=".y.tmp")
    os.close(tmp_fd)
    try:
        with open(out_path, "wb") as fx, open(tmp_y, "wb") as fy:
            fx.write(struct.pack(">5I", MAGIC, 0, 3, H, W))  # count patched below
            for kind, payload in tqdm(jobs, desc=desc):
                if kind == "nyu":
                    s = src.nyu_sample(payload)
                elif kind == "diode":
                    s = src.diode_sample(payload)
                else:
                    s = src.vkitti_sample(*payload)
                if s is None:
                    continue
                x, y = s
                fx.write(x.astype("<f4").tobytes())
                fy.write(y.astype("<f4").tobytes())
                count += 1
        with open(out_path, "r+b") as fx:
            fx.write(struct.pack(">5I", MAGIC, count, 3, H, W))
            fx.seek(0, os.SEEK_END)
            with open(tmp_y, "rb") as fy:
                while True:
                    chunk = fy.read(64 << 20)
                    if not chunk:
                        break
                    fx.write(chunk)
    finally:
        os.remove(tmp_y)
    size_gb = os.path.getsize(out_path) / 1e9
    print(f"wrote {count} samples ({size_gb:.2f} GB) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--vkitti-per-shard", type=int, default=2000)
    ap.add_argument("--test", action="store_true", help="write the held-out test set instead of a shard")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    nyu_train, nyu_test = nyu_indices()
    diode_train, diode_test = diode_items()
    vk_train, vk_test = vkitti_items()
    print(f"NYU {len(nyu_train)}/{len(nyu_test)} | DIODE {len(diode_train)}/{len(diode_test)} | "
          f"vKITTI {len(vk_train)}/{len(vk_test)}  (train/test)")

    if args.test:
        jobs = [("nyu", int(i)) for i in nyu_test] + [("diode", b) for b in diode_test] + \
               [("vkitti", (r, d, 10_000_000 + k)) for k, (r, d) in enumerate(vk_test)]
    else:
        # Each shard takes a different, disjoint slice of vKITTI.
        vk_slice = vk_train[args.shard::args.num_shards][:args.vkitti_per_shard]
        base = args.shard * len(vk_train)
        jobs = [("nyu", int(i)) for i in nyu_train] + [("diode", b) for b in diode_train] + \
               [("vkitti", (r, d, base + k)) for k, (r, d) in enumerate(vk_slice)]
        order = np.random.RandomState(1000 + args.shard).permutation(len(jobs))
        jobs = [jobs[i] for i in order]

    src = Sources()
    write_bin(args.out, jobs, src, "test set" if args.test else f"shard {args.shard}")


if __name__ == "__main__":
    main()
