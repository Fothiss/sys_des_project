"""Препроцессинг картинки для модели: ровно как при обучении."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from sys_des_project.config import S3_BUCKET
from sys_des_project.storage import get_s3_client

IMAGE_SIZE = 32
FloatArray = npt.NDArray[np.float32]


def load_stats(stats_path: str) -> tuple[FloatArray, FloatArray]:
    """mean/std из stats.json: из локального файла или из S3 (по ключу)."""
    path = Path(stats_path)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        client = get_s3_client()
        payload = json.loads(client.get_object(Bucket=S3_BUCKET, Key=stats_path)["Body"].read())
    mean = cast(FloatArray, np.asarray(payload["mean"], dtype=np.float32))
    std = cast(FloatArray, np.asarray(payload["std"], dtype=np.float32))
    return mean, std


def preprocess_image(image_bytes: bytes, mean: FloatArray, std: FloatArray) -> FloatArray:
    """bytes -> тензор [1, 3, 32, 32] с той же нормализацией, что при обучении."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = cast(FloatArray, np.asarray(rgb, dtype=np.float32) / 255.0)
    array = array.transpose(2, 0, 1)
    array = (array - mean[:, None, None]) / std[:, None, None]
    return array[None]
