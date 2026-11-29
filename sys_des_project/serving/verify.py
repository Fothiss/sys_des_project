"""Проверка: модель в сервисе даёт те же метрики, что при обучении."""

from __future__ import annotations

import json
from typing import Any

import httpx
import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm
import typer

from sys_des_project.config import S3_BUCKET
from sys_des_project.storage import get_s3_client
from sys_des_project.training.config import DataConfig
from sys_des_project.training.data import ensure_dataset, resolve_local_dir

METRICS = ("loss", "accuracy", "macro_f1")


def main(
    base_url: str = typer.Option("http://localhost:8080", "--base-url"),
    data_s3_path: str = typer.Option("processed/cifar10/v1", "--data-s3-path"),
    model_s3_path: str = typer.Option(
        "models/cifar10-simple-cnn/best-bs64-lr0.001-seed42",
        "--model-s3-path",
    ),
    tol_loss: float = typer.Option(0.01, "--tol-loss"),
    tol_accuracy: float = typer.Option(0.01, "--tol-accuracy"),
    tol_f1: float = typer.Option(0.01, "--tol-f1"),
    limit: int | None = typer.Option(None, "--limit"),
) -> None:
    """Прогоняет test через обёртку и сравнивает метрики с metrics.json."""
    data_cfg = DataConfig(s3_path=data_s3_path)
    root = resolve_local_dir(data_cfg)
    ensure_dataset(data_cfg, root)

    payload = json.loads((root / "annotations" / "test.json").read_text(encoding="utf-8"))
    records: list[Any] = list(payload["images"])
    if limit is not None:
        records = records[:limit]

    s3 = get_s3_client()
    metrics_obj = json.loads(
        s3.get_object(Bucket=S3_BUCKET, Key=f"{model_s3_path.rstrip('/')}/metrics.json")[
            "Body"
        ].read()
    )
    trained = metrics_obj["test"]

    total_loss = 0.0
    targets: list[int] = []
    preds: list[int] = []
    http = httpx.Client(base_url=base_url, timeout=60.0)
    try:
        for record in tqdm(records, desc="verify"):
            label = int(record["label"])
            filename = str(record["file_name"])
            image_bytes = (root / filename).read_bytes()
            response = http.post("/predict", files={"file": (filename, image_bytes, "image/png")})
            response.raise_for_status()
            probs = response.json()["probabilities"]
            total_loss += -float(np.log(max(float(probs[label]), 1e-12)))
            preds.append(int(np.argmax(probs)))
            targets.append(label)
    finally:
        http.close()

    n = len(records)
    served = {
        "loss": total_loss / n,
        "accuracy": sum(t == p for t, p in zip(targets, preds, strict=True)) / n,
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0.0)),
    }
    tolerances = {"loss": tol_loss, "accuracy": tol_accuracy, "macro_f1": tol_f1}

    print(f"{'метрика':<10} {'обучение':>12} {'сервис':>12} {'разница':>12} {'допуск':>12}")
    failed = False
    for name in METRICS:
        train_value = float(trained[name])
        served_value = float(served[name])
        diff = abs(served_value - train_value)
        failed = failed or diff > tolerances[name]
        print(
            f"{name:<10} {train_value:>12.6f} {served_value:>12.6f} {diff:>12.6f} {tolerances[name]:>12.6f}"
        )

    if failed:
        raise typer.Exit(code=1)
    print("OK: все метрики в пределах допусков")


if __name__ == "__main__":
    typer.run(main)
