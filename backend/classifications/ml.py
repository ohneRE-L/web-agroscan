"""
OEM-Lightweight inference for agroscan-main.

This integrates the code from `agroscan-main/oem-lightweight/` (SparseMask by default)
and produces a single PNG overlay image with a class-percent table rendered on it.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_OEM_INIT_LOCK = threading.Lock()
_OEM_INITIALIZED = False

_oem_config = None
_sparsemask_fn = None
_SegEvaluator = None
_show_prediction = None
_open_image = None

_sparse_model = None


def _ensure_oem_imports():
    """
    OEM-Lightweight's `oem-lightweight/config.py` uses `osp.realpath(".")` as the repo root.
    That means the correctness depends on current working directory at import time.
    """
    global _OEM_INITIALIZED, _oem_config, _sparsemask_fn, _SegEvaluator, _show_prediction, _open_image
    if _OEM_INITIALIZED:
        return

    with _OEM_INIT_LOCK:
        if _OEM_INITIALIZED:
            return

        # Root of `agroscan-main/oem-lightweight`
        oem_root = Path(__file__).resolve().parents[2] / "oem-lightweight"

        # Make OEM imports work (model/evaluator/utils are in `oem_lightweight/*`)
        sys.path.insert(0, str(oem_root))
        sys.path.insert(0, str(oem_root / "oem_lightweight"))
        sys.path.insert(0, str(oem_root / "fasterseg_api"))
        sys.path.insert(0, str(oem_root / "sparsemask_api"))

        cwd = os.getcwd()
        try:
            # Important: OEM config resolves paths relative to CWD at import time.
            os.chdir(str(oem_root))

            # `config.py` inside OEM_ROOT defines `config = EasyDict()`
            from config import config as oem_config  # type: ignore
            from oem_lightweight.evaluator import SegEvaluator  # type: ignore
            from oem_lightweight.model import sparsemask  # type: ignore
            from oem_lightweight.utils import show_prediction, _open_image  # type: ignore

            _oem_config = oem_config
            _SegEvaluator = SegEvaluator
            _sparsemask_fn = sparsemask
            _show_prediction = show_prediction
            _open_image = _open_image
        finally:
            os.chdir(cwd)

        _OEM_INITIALIZED = True


def _get_sparse_model():
    global _sparse_model
    if _sparse_model is not None:
        return _sparse_model

    _ensure_oem_imports()

    oem_root = Path(__file__).resolve().parents[2] / "oem-lightweight"
    arch_path = oem_root / "models" / "SparseMask" / "mask_thres_0.001.npy"
    weights_path = oem_root / "models" / "SparseMask" / "checkpoint_63750.pth.tar"

    if not arch_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            "Не найдены веса OEM-Lightweight SparseMask.\n"
            f"  arch: {arch_path}\n"
            f"  weights: {weights_path}\n\n"
            "Скачай файлы по ссылкам из `agroscan-main/oem-lightweight/README.md` "
            "и положи их в `agroscan-main/oem-lightweight/models/SparseMask/`."
        )

    # Lazy-load model once, keep in memory
    _sparse_model = _sparsemask_fn(mask=str(arch_path), weights=str(weights_path))
    return _sparse_model


def run_model(original_image_path: str, result_save_path: str) -> str:
    """
    Run OEM-Lightweight (SparseMask) on the uploaded image and save the result.

    The resulting image is an overlay (colored segmentation) with a left-top
    table of class percentages. Returns `result_save_path`.
    """
    _ensure_oem_imports()
    assert _oem_config is not None
    assert _SegEvaluator is not None
    assert _show_prediction is not None
    assert _open_image is not None

    network = _get_sparse_model()  # dict(model=..., name="SparseMask")

    # OEM utility loads via cv2 and resizes to 1024x1024 (same as in algo_server.py)
    img = _open_image(original_image_path)
    if img is None:
        raise RuntimeError(f"Не удалось прочитать входной файл: {original_image_path}")

    h, w, _ = img.shape
    dummy_label = np.zeros((h, w), dtype=np.uint8)  # metrics are not used; placeholder for evaluator
    data = {"img": img, "label": dummy_label, "filename": "input"}

    evaluator = _SegEvaluator(_oem_config, data, network)
    pred = evaluator.evaluate()  # HxW, classes 0..7

    # Create overlay in BGR space first (OEM utils use OpenCV conventions)
    colored_bgr = _show_prediction(_oem_config.class_colors, -1, img, pred)

    flat = pred.reshape(-1)
    counts = np.bincount(flat, minlength=_oem_config.num_classes)
    total = int(counts.sum()) or 1
    percents = counts.astype(np.float32) * 100.0 / float(total)

    # UI легенда на русском. Чтобы таблица на итоговом изображении
    # совпадала с легендой, используем те же подписи.
    rus_class_names = [
        "Голая земля",
        "Пастбища",
        "Застройка",
        "Дорога",
        "Деревья",
        "Вода",
        "Пашня",
        "Здания",
    ]

    lines = []
    for idx, p in enumerate(percents):
        lines.append((idx, f"{rus_class_names[idx]}: {p:.1f}%"))

    # OpenCV fonts не поддерживают кириллицу, поэтому рендерим текст таблицы через PIL.
    # Берем системный шрифт, который поддерживает русский: arial.ttf.
    try:
        pil_font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size=18)
    except Exception:
        pil_font = ImageFont.load_default()

    # Измеряем размеры строк через PIL textbbox (надёжнее для кириллицы)
    tmp_img = Image.new("RGB", (10, 10))
    tmp_draw = ImageDraw.Draw(tmp_img)
    max_width = 0
    line_height = 0
    for _, line in lines:
        bbox = tmp_draw.textbbox((0, 0), line, font=pil_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        max_width = max(max_width, tw)
        line_height = max(line_height, th)

    padding = 8
    color_box_size = max(12, line_height - 2)
    text_offset = color_box_size + 6
    box_w = text_offset + max_width + padding * 2
    box_h = line_height * len(lines) + padding * 2 + 4 * (len(lines) - 1)

    # Draw table (black background)
    x0, y0 = 10, 10
    x1, y1 = x0 + box_w, y0 + box_h
    cv2.rectangle(colored_bgr, (x0, y0), (x1, y1), (0, 0, 0), thickness=-1)

    y_text = y0 + padding + line_height
    for idx, line in lines:
        # class_colors in OEM are in BGR order
        cx, cy = x0 + padding, y_text - line_height + 2
        color_bgr = tuple(int(c) for c in _oem_config.class_colors[idx])
        cv2.rectangle(
            colored_bgr,
            (cx, cy),
            (cx + color_box_size, cy + color_box_size),
            color_bgr,
            thickness=-1,
        )
        cv2.rectangle(
            colored_bgr,
            (cx, cy),
            (cx + color_box_size, cy + color_box_size),
            (255, 255, 255),
            thickness=1,
        )
        # Рисуем кириллический текст через PIL поверх уже нарисованных прямоугольников
        # (переводим координату cv2 baseline в top-left для PIL).
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(colored_rgb)
        pil_draw = ImageDraw.Draw(pil_img)
        text_pos = (x0 + padding + text_offset, y_text - line_height + 2)
        pil_draw.text(text_pos, line, font=pil_font, fill=(255, 255, 255))
        colored_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        y_text += line_height + 4

    # Convert to RGB for saving/serving via browser
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    Path(result_save_path).parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(result_save_path, colored_rgb)
    if not ok:
        raise RuntimeError(f"Не удалось сохранить результат: {result_save_path}")

    return result_save_path
