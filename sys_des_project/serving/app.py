"""HTTP-обёртка над Triton: принимает картинку, возвращает класс и вероятности."""

from __future__ import annotations

import os
from typing import Annotated, Any, cast

from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
import tritonclient.grpc as grpcclient

from sys_des_project.config import CIFAR_CLASSES
from sys_des_project.serving.preprocess import FloatArray, load_stats, preprocess_image

TRITON_URL = os.getenv("TRITON_URL", "localhost:8001")
MODEL_NAME = os.getenv("MODEL_NAME", "cifar_cnn")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
STATS_PATH = os.getenv("STATS_PATH", "processed/cifar10/v1/stats.json")

app = FastAPI(title="CIFAR-10 serving wrapper")

MEAN, STD = load_stats(STATS_PATH)
client = grpcclient.InferenceServerClient(url=TRITON_URL)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        server_ready = client.is_server_ready()
        model_ready = client.is_model_ready(MODEL_NAME, MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Triton недоступен: {exc}") from exc
    if not server_ready or not model_ready:
        raise HTTPException(status_code=503, detail="Triton или модель не готовы")
    return {"status": "ok"}


@app.post("/predict")
def predict(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    image_bytes = file.file.read()
    try:
        array = preprocess_image(image_bytes, MEAN, STD)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Не удалось прочитать изображение: {exc}"
        ) from exc

    inputs = grpcclient.InferInput("input", array.shape, "FP32")
    inputs.set_data_from_numpy(array)
    outputs = grpcclient.InferRequestedOutput("logits")
    try:
        result = client.infer(MODEL_NAME, [inputs], model_version=MODEL_VERSION, outputs=[outputs])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ошибка Triton: {exc}") from exc

    logits = cast(FloatArray, np.asarray(result.as_numpy("logits")[0], dtype=np.float32))
    probabilities = softmax(logits).tolist()
    class_id = int(np.argmax(logits))
    return {
        "class_id": class_id,
        "class_name": CIFAR_CLASSES[class_id],
        "classes": CIFAR_CLASSES,
        "probabilities": probabilities,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


def softmax(logits: FloatArray) -> FloatArray:
    exp = np.exp(logits - np.max(logits))
    return cast(FloatArray, exp / exp.sum())
