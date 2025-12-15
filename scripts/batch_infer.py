#!/usr/bin/env python3
"""
Offline batch inference over a folder of images with batching, caching, and basic throughput stats.
No retraining required.

Example:
  python scripts/batch_infer.py --images_dir data/Images \
    --model outputs/models/<your_model>/best_model --out outputs/batch_captions.json \
    --batch 16 --workers 4
"""
import argparse
import json
import os
import time
import hashlib
from typing import List, Dict

import torch
from torch.utils.data import DataLoader
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import mlflow


def list_images(images_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    return [f for f in os.listdir(images_dir) if os.path.splitext(f.lower())[1] in exts]


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collate(items):
    # items: list of (image_tensor, name)
    images = [it[0] for it in items]
    names = [it[1] for it in items]
    return images, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--model", required=True, help="Path to fine-tuned model or HF id")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2, help="Data loader workers (CPU threads for preprocessing)")
    ap.add_argument("--max_images", type=int, default=0, help="Optional limit")
    ap.add_argument("--cache", type=str, default="outputs/cache/batch_cache.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained(args.model)
    model = BlipForConditionalGeneration.from_pretrained(args.model).to(device)
    model.eval()

    # Prepare list
    names = list_images(args.images_dir)
    if args.max_images:
        names = names[: args.max_images]
    if not names:
        print("No images found.")
        return

    # Load cache
    cache: Dict[str, str] = {}
    if os.path.exists(args.cache):
        try:
            with open(args.cache, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    # Dataset-like iterable
    class _Iter:
        def __len__(self):
            return len(names)

        def __getitem__(self, i):
            name = names[i]
            path = os.path.join(args.images_dir, name)
            img = Image.open(path).convert("RGB")
            # Defer processing to batching step; return PIL and name
            return img, name

    loader = DataLoader(_Iter(), batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)

    results: Dict[str, str] = {}
    t0 = time.time()
    total_cached = 0
    total_new = 0

    with torch.no_grad():
        for images, batch_names in loader:
            # Check cache per file
            to_idx = []
            pending_imgs = []
            for i, name in enumerate(batch_names):
                path = os.path.join(args.images_dir, name)
                key = sha1_file(path)
                if key in cache:
                    results[name] = cache[key]
                    total_cached += 1
                else:
                    to_idx.append((i, key, name))
                    pending_imgs.append(images[i])

            if not pending_imgs:
                continue

            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    inputs = processor(images=pending_imgs, return_tensors="pt").to(device)
                    outputs = model.generate(**inputs, max_length=50, num_beams=4, early_stopping=True)
            else:
                inputs = processor(images=pending_imgs, return_tensors="pt").to(device)
                outputs = model.generate(**inputs, max_length=50, num_beams=4, early_stopping=True)
            caps = [processor.decode(o, skip_special_tokens=True).strip() for o in outputs]

            for j, (i, key, name) in enumerate(to_idx):
                cap = caps[j]
                results[name] = cap
                cache[key] = cap
                total_new += 1

    dt = time.time() - t0
    ips = len(names) / dt
    print(f"Processed {len(names)} images in {dt:.2f}s  ({ips:.2f} img/s) | new:{total_new} cache:{total_cached}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(args.cache, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    print(f"Saved captions -> {args.out}")

    # Log to MLflow (offline)
    try:
        mlflow.set_tracking_uri('sqlite:///mlruns.db')
        mlflow.set_experiment('offline-inference')
        with mlflow.start_run(run_name='batch_infer'):
            mlflow.log_params({
                'task': 'batch_infer',
                'model': args.model,
                'images_dir': args.images_dir,
                'batch': args.batch,
                'workers': args.workers,
                'device': str(device),
                'max_images': args.max_images or -1
            })
            mlflow.log_metrics({
                'images': len(names),
                'img_per_sec': ips,
                'duration_sec': dt,
                'cached': total_cached,
                'new': total_new
            })
            if os.path.exists(args.out):
                mlflow.log_artifact(args.out)
    except Exception as e:
        print(f"MLflow logging skipped: {e}")


if __name__ == "__main__":
    main()
