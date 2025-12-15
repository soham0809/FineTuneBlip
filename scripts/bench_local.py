#!/usr/bin/env python3
"""
Local load generator for the FastAPI server. Sends concurrent requests and reports throughput and latency percentiles.

Example:
  python scripts/bench_local.py --url http://127.0.0.1:8000/infer \
    --images_dir data/Images --concurrency 8 --duration 30
"""
import argparse
import asyncio
import os
import random
import time
from typing import List

import httpx
import mlflow


def list_images(images_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    files = [os.path.join(images_dir, f) for f in os.listdir(images_dir) if os.path.splitext(f.lower())[1] in exts]
    if not files:
        raise SystemExit("No images found in images_dir")
    return files


async def worker(client: httpx.AsyncClient, url: str, images: List[str], end_time: float, latencies: List[float]):
    while time.time() < end_time:
        path = random.choice(images)
        with open(path, "rb") as f:
            files = {"file": (os.path.basename(path), f, "image/jpeg")}
            t0 = time.perf_counter()
            try:
                r = await client.post(url, files=files, timeout=60.0)
                r.raise_for_status()
            except Exception:
                pass
            lat = (time.perf_counter() - t0) * 1000
            latencies.append(lat)


async def main_async(args):
    images = list_images(args.images_dir)
    latencies: List[float] = []
    async with httpx.AsyncClient() as client:
        end_time = time.time() + args.duration
        tasks = [asyncio.create_task(worker(client, args.url, images, end_time, latencies)) for _ in range(args.concurrency)]
        await asyncio.gather(*tasks)
    latencies.sort()
    if not latencies:
        print("No requests completed.")
        return
    def pct(p):
        idx = int(p * (len(latencies)-1))
        return latencies[idx]
    total = len(latencies)
    rps = total / args.duration
    print(f"Requests: {total}  Duration: {args.duration}s  RPS: {rps:.2f}")
    print(f"Latency ms: p50={pct(0.50):.1f}  p95={pct(0.95):.1f}  p99={pct(0.99):.1f}")

    # Log to MLflow (offline)
    try:
        mlflow.set_tracking_uri('sqlite:///mlruns.db')
        mlflow.set_experiment('offline-inference')
        with mlflow.start_run(run_name='api_bench'):
            mlflow.log_params({
                'task': 'api_bench',
                'url': args.url,
                'images_dir': args.images_dir,
                'concurrency': args.concurrency,
                'duration': args.duration
            })
            mlflow.log_metrics({
                'requests': total,
                'rps': rps,
                'latency_p50_ms': pct(0.50),
                'latency_p95_ms': pct(0.95),
                'latency_p99_ms': pct(0.99)
            })
    except Exception as e:
        print(f"MLflow logging skipped: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/infer")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--duration", type=int, default=15)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
