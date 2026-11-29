"""Экспорт чекпоинта из S3 в ONNX и сборка model repository для Triton."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import typer

from sys_des_project.config import CIFAR_CLASSES, PROJ_ROOT, S3_BUCKET
from sys_des_project.storage import get_s3_client
from sys_des_project.training.config import load_config
from sys_des_project.training.models import build_model

INPUT_NAME = "input"
OUTPUT_NAME = "logits"
MAX_BATCH_SIZE = 64
IMAGE_SHAPE = (3, 32, 32)
NUM_CLASSES = len(CIFAR_CLASSES)


def main(
    s3_path: str = typer.Option(
        ...,
        "--s3-path",
        help="S3-ключ чекпоинта без имени бакета, напр. models/<experiment>/<run>",
    ),
    model_name: str = typer.Option("cifar_cnn", "--model-name", help="Имя модели в Triton"),
) -> None:
    """Скачивает model.pt + config.yaml, экспортирует ONNX и собирает model repository."""
    prefix = s3_path.strip("/") + "/"
    client = get_s3_client()

    cache = PROJ_ROOT / "runs" / "export" / model_name
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / "model.pt"
    config_path = cache / "config.yaml"
    client.download_file(S3_BUCKET, prefix + "model.pt", str(checkpoint))
    client.download_file(S3_BUCKET, prefix + "config.yaml", str(config_path))

    cfg = load_config(config_path)
    model = build_model(cfg.model, NUM_CLASSES)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    version_dir = PROJ_ROOT / "model_repository" / model_name / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = version_dir / "model.onnx"

    batch_dim = torch.export.Dim("batch", max=MAX_BATCH_SIZE)
    torch.onnx.export(
        model,
        (torch.randn(2, *IMAGE_SHAPE),),
        str(onnx_path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes={"x": {0: batch_dim}},
        external_data=False,
    )

    _check_names(onnx_path)
    _check_parity(model, onnx_path)
    print(f"Готово: {onnx_path} (динамический батч до {MAX_BATCH_SIZE})")


def _check_names(onnx_path: Path) -> None:
    """Имена входа/выхода ONNX должны совпадать с config.pbtxt."""
    graph = onnx.load(str(onnx_path)).graph
    actual_in = graph.input[0].name
    actual_out = graph.output[0].name
    if actual_in != INPUT_NAME or actual_out != OUTPUT_NAME:
        raise RuntimeError(
            f"Имена в ONNX ({actual_in!r} / {actual_out!r}) не совпадают с config.pbtxt "
            f"({INPUT_NAME!r} / {OUTPUT_NAME!r}). Поправь config.pbtxt или имена экспорта."
        )


def _check_parity(model: torch.nn.Module, onnx_path: Path) -> None:
    """Одни и те же входы через PyTorch и ONNX Runtime должны давать близкие логиты."""
    sample = torch.randn(3, *IMAGE_SHAPE)
    with torch.no_grad():
        torch_logits = model(sample).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (ort_logits,) = session.run([OUTPUT_NAME], {INPUT_NAME: sample.numpy()})
    np.testing.assert_allclose(torch_logits, ort_logits, rtol=1e-4, atol=1e-4)
    print("Сверка логитов PyTorch vs ONNX Runtime: OK")


if __name__ == "__main__":
    typer.run(main)
