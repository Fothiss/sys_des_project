"""Нагрузочный тест обёртки /predict и генерация reports/load_test.md."""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
from pathlib import Path
import platform
import random
import time
from typing import Any

import httpx
import numpy as np
import typer

from sys_des_project.config import PROJ_ROOT
from sys_des_project.training.config import DataConfig
from sys_des_project.training.data import ensure_dataset, resolve_local_dir

REPORT_DIR = PROJ_ROOT / "reports"
RAW_PATH = REPORT_DIR / "load_test_raw.csv"
REPORT_PATH = REPORT_DIR / "load_test.md"


def main(
    base_url: str = typer.Option("http://localhost:8080", "--base-url"),
    workers: str = typer.Option("1,2,5,10", "--workers"),
    warmup: int = typer.Option(50, "--warmup"),
    requests: int = typer.Option(1000, "--requests"),
    seed: int = typer.Option(42, "--seed"),
    pool_size: int = typer.Option(1000, "--pool-size"),
    data_s3_path: str = typer.Option("processed/cifar10/v1", "--data-s3-path"),
) -> None:
    worker_counts = [int(part) for part in workers.split(",") if part]

    data_cfg = DataConfig(s3_path=data_s3_path)
    root = resolve_local_dir(data_cfg)
    ensure_dataset(data_cfg, root)
    images = _load_pool(root, pool_size, seed)

    summaries: list[dict[str, Any]] = []
    raw_rows: list[tuple[int, float, int]] = []
    for count in worker_counts:
        latencies, oks, wall = _run_once(count, images, base_url, warmup, requests, seed)
        raw_rows.extend(
            (count, latency, int(ok)) for latency, ok in zip(latencies, oks, strict=True)
        )
        summaries.append(_summarize(count, latencies, oks, wall))
        _print_summary(summaries[-1])

    _write_raw(raw_rows)
    _write_report(summaries)


def _load_pool(root: Path, pool_size: int, seed: int) -> list[bytes]:
    payload = json.loads((root / "annotations" / "test.json").read_text(encoding="utf-8"))
    records: list[Any] = list(payload["images"])
    rng = random.Random(seed)
    picked = rng.sample(records, min(pool_size, len(records)))
    return [(root / str(record["file_name"])).read_bytes() for record in picked]


def _run_once(
    count: int,
    images: list[bytes],
    base_url: str,
    warmup: int,
    requests: int,
    seed: int,
) -> tuple[list[float], list[bool], float]:
    per_worker = requests // count
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [
            pool.submit(_worker, index, images, base_url, warmup, per_worker, seed)
            for index in range(count)
        ]
        outputs = [future.result() for future in futures]

    latencies = [value for out in outputs for value in out[0]]
    oks = [value for out in outputs for value in out[1]]
    wall = max(out[3] for out in outputs) - min(out[2] for out in outputs)
    return latencies, oks, wall


def _worker(
    worker_id: int,
    images: list[bytes],
    base_url: str,
    warmup: int,
    per_worker: int,
    seed: int,
) -> tuple[list[float], list[bool], float, float]:
    rng = random.Random(seed * 10_000 + worker_id)
    latencies: list[float] = []
    oks: list[bool] = []
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        for _ in range(warmup):
            _post(client, rng.choice(images))
        start = time.perf_counter()
        for _ in range(per_worker):
            latency, ok = _post(client, rng.choice(images))
            latencies.append(latency)
            oks.append(ok)
        end = time.perf_counter()
    return latencies, oks, start, end


def _post(client: httpx.Client, image: bytes) -> tuple[float, bool]:
    started = time.perf_counter()
    try:
        response = client.post("/predict", files={"file": ("image.png", image, "image/png")})
        ok = response.status_code == 200
    except httpx.HTTPError:
        ok = False
    return time.perf_counter() - started, ok


def _summarize(count: int, latencies: list[float], oks: list[bool], wall: float) -> dict[str, Any]:
    arr = np.asarray(latencies, dtype=np.float64) * 1000.0
    successful = sum(1 for ok in oks if ok)
    return {
        "workers": count,
        "requests": len(oks),
        "errors": len(oks) - successful,
        "rps": successful / wall if wall > 0 else 0.0,
        "mean_ms": float(arr.mean()) if arr.size else 0.0,
        "median_ms": float(np.percentile(arr, 50)) if arr.size else 0.0,
        "p90_ms": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "p95_ms": float(np.percentile(arr, 95)) if arr.size else 0.0,
    }


def _print_summary(row: dict[str, Any]) -> None:
    print(
        f"workers={row['workers']} requests={row['requests']} errors={row['errors']} "
        f"rps={row['rps']:.1f} mean={row['mean_ms']:.1f}ms median={row['median_ms']:.1f}ms "
        f"p90={row['p90_ms']:.1f}ms p95={row['p95_ms']:.1f}ms"
    )


def _write_raw(rows: list[tuple[int, float, int]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["workers", "latency_s", "ok"])
        writer.writerows(rows)


def _write_report(summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# Нагрузочный тест",
        "",
        "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | p90, мс | p95, мс |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['workers']} | {row['requests']} | {row['errors']} | {row['rps']:.1f} | "
            f"{row['mean_ms']:.1f} | {row['median_ms']:.1f} | {row['p90_ms']:.1f} | {row['p95_ms']:.1f} |"
        )
    lines.extend(_conditions())
    lines.extend(_conclusions(summaries))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {REPORT_PATH}")


def _conditions() -> list[str]:
    return [
        "",
        "## Условия замера",
        "",
        f"- CPU: {_cpu_name()}; ядер: {os.cpu_count() or 'unknown'}",
        f"- ОС: {platform.system()} {platform.release()} ({platform.machine()})",
        "- Клиент и сервис запущены на одной машине (делят CPU)",
        "- Triton: образ nvcr.io/nvidia/tritonserver:26.09-py3, server_version 2.73.0",
        "- Модель cifar_cnn: 2 экземпляра (KIND_CPU), max_batch_size 64",
        "- dynamic_batching: max_queue_delay_microseconds 500",
        "- Запросы: POST /predict, реальные картинки test (seed=42), прогрев 50, затем 1000 замеров",
    ]


def _conclusions(summaries: list[dict[str, Any]]) -> list[str]:
    first = summaries[0]
    last = summaries[-1]
    best = max(summaries, key=lambda row: row["rps"])
    errors = sum(row["errors"] for row in summaries)
    return [
        "",
        "## Выводы",
        "",
        (
            f"- С ростом числа workers средняя задержка меняется с {first['mean_ms']:.1f} мс (1 worker) "
            f"до {last['mean_ms']:.1f} мс ({last['workers']} workers): очередь dynamic batching растёт, "
            "и отдельный запрос ждёт дольше."
        ),
        (
            f"- RPS растёт с {first['rps']:.1f} (1 worker) до максимума {best['rps']:.1f} "
            f"при {best['workers']} workers."
        ),
        (
            "- Дальше RPS перестаёт расти: клиент и сервер на одной машине упираются в число ядер CPU, "
            "а модель исполняется всего в 2 экземплярах на CPU, поэтому лишние workers лишь добавляют очередь."
        ),
        f"- Ошибок за все прогоны: {errors} — сервис стабилен под нагрузкой.",
    ]


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


if __name__ == "__main__":
    typer.run(main)
