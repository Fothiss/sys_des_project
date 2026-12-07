"""Gradio-демка: отправляет картинку в обёртку ДЗ №4 и показывает топ-5 классов."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import gradio as gr
import httpx
from PIL import Image

WRAPPER_URL = os.getenv("WRAPPER_URL", "http://localhost:8080")
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
EXAMPLE_DIR = Path(__file__).resolve().parent / "examples"
TOP_K = 5
WHAT_MODEL_SEES = 32
DISPLAY_SIZE = 224
TIMEOUT_SECONDS = 10.0


def predict(
    image: Image.Image | None,
) -> tuple[Image.Image, Image.Image, dict[str, float], str]:
    """Отправляет картинку в обёртку и возвращает картинку, топ-5 и имя модели."""
    if image is None:
        raise gr.Error("Сначала загрузите картинку.")
    payload = _call_wrapper(_to_png_bytes(image))
    classes = [str(name) for name in payload["classes"]]
    probabilities = [float(value) for value in payload["probabilities"]]
    top = _top_k(classes, probabilities)
    meta = f"{payload['model_name']}, версия {payload['model_version']}"
    thumbnail = _as_model_sees(image)
    return image, thumbnail, top, meta


def _to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _call_wrapper(png_bytes: bytes) -> dict[str, Any]:
    try:
        response = httpx.post(
            f"{WRAPPER_URL}/predict",
            files={"file": ("image.png", png_bytes, "image/png")},
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise gr.Error(
            f"Обёртка не ответила за {TIMEOUT_SECONDS:.0f} секунд. "
            "Проверьте, что `make demo-up` запущен."
        ) from exc
    except httpx.HTTPError as exc:
        raise gr.Error("Обёртка недоступна. Проверьте, что `make demo-up` запущен.") from exc
    if response.status_code >= 400:
        raise gr.Error(f"Обёртка вернула ошибку {response.status_code}: {_error_detail(response)}")
    payload: dict[str, Any] = response.json()
    return payload


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(body, dict):
        return str(body.get("detail", body))
    return str(body)


def _top_k(classes: list[str], probabilities: list[float]) -> dict[str, float]:
    order = sorted(range(len(probabilities)), key=lambda i: probabilities[i], reverse=True)
    return {classes[i]: probabilities[i] for i in order[:TOP_K]}


def _as_model_sees(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize(
        (WHAT_MODEL_SEES, WHAT_MODEL_SEES), Image.Resampling.BILINEAR
    )
    return small.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.NEAREST)


def _example_rows() -> list[list[str]]:
    if not EXAMPLE_DIR.is_dir():
        return []
    return [[str(path)] for path in sorted(EXAMPLE_DIR.glob("*.png"))]


def build_demo() -> gr.Blocks:
    demo = gr.Blocks(title="CIFAR-10 demo")
    with demo:
        gr.Markdown(
            "# CIFAR-10: что думает модель\n"
            "Модель обучена на CIFAR-10 — 10 классов: airplane, automobile, bird, cat, "
            "deer, dog, frog, horse, ship, truck. Картинка уменьшается до 32×32, поэтому "
            "фото человека модель, скорее всего, назовёт «лягушкой» или «птицей»: других "
            "классов она не знает."
        )
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Загрузите картинку (PNG/JPEG)")
                run_button = gr.Button("Предсказать", variant="primary")
            with gr.Column():
                image_output = gr.Image(label="Загруженная картинка", interactive=False)
                thumbnail_output = gr.Image(label="Как видит модель (32×32)", interactive=False)
                label_output = gr.Label(
                    num_top_classes=TOP_K, label="Топ-5 классов (confidence, %)"
                )
                model_output = gr.Textbox(label="Модель", interactive=False)
        gr.Markdown("**Примеры из test** — кликните, чтобы отправить в модель:")
        examples = _example_rows()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=image_input,
                outputs=[image_output, thumbnail_output, label_output, model_output],
                fn=predict,
                run_on_click=True,
            )
        run_button.click(
            predict,
            inputs=image_input,
            outputs=[image_output, thumbnail_output, label_output, model_output],
        )
    return demo


def main() -> None:
    build_demo().launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
    )


if __name__ == "__main__":
    main()
