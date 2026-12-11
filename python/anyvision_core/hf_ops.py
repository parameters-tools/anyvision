"""Hugging Face model inspection, downloading, VRAM-aware loading, smoke testing, and inference."""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import huggingface_hub
import PIL
import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
from PIL import Image
from tqdm import tqdm as _BaseTqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .protocol import emit_progress
from .registry import REGISTRY_PATH, list_models, remove_model_entry, resolve_model, save_model_entry

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

BYTES_PER_PARAM: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp32": 4.0,
}


class EngineState:
    """Holds the currently loaded model and processor in memory."""

    def __init__(self) -> None:
        self.model_id: str | None = None
        self.model: Any = None
        self.processor: Any = None
        self.device: str | None = None
        self.dtype: str | None = None
        self.vram_mb: float = 0.0
        self.num_labels: int = 0
        self.smoke_latency_ms: float = 0.0

    def unload(self) -> bool:
        was_loaded = self.model is not None
        self.model = None
        self.processor = None
        self.model_id = None
        self.device = None
        self.dtype = None
        self.vram_mb = 0.0
        self.num_labels = 0
        self.smoke_latency_ms = 0.0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return was_loaded


STATE = EngineState()


def _format_mb(num_bytes: float) -> float:
    return round(num_bytes / (1024 * 1024), 1)


def _gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False, "name": None, "free_mb": 0.0, "total_mb": 0.0, "bf16_supported": False}
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "free_mb": _format_mb(free_b),
        "total_mb": _format_mb(total_b),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def inspect_model(req_id: int, model_id: str) -> dict[str, Any]:
    """Ping Hugging Face Hub, verify weights & image-classification config, and list precision options."""
    emit_progress(req_id, "inspect", f"Checking Hugging Face Hub for '{model_id}'...")
    api = HfApi()
    try:
        info = api.model_info(model_id, files_metadata=True)
    except RepositoryNotFoundError as exc:
        raise ValueError(f"Model '{model_id}' was not found on Hugging Face Hub.") from exc
    except HfHubHTTPError as exc:
        raise ValueError(f"Hugging Face Hub error for '{model_id}': {exc}") from exc

    siblings = info.siblings or []
    safetensors_files = [s for s in siblings if s.rfilename.endswith(".safetensors")]
    bin_files = [s for s in siblings if s.rfilename.endswith(".bin")]

    if not safetensors_files and not bin_files:
        raise ValueError(
            f"No model weight files (.safetensors or .bin) found in '{model_id}'."
        )

    use_safetensors = len(safetensors_files) > 0
    weight_files = safetensors_files if use_safetensors else bin_files
    raw_weight_bytes = sum((s.size or 0) for s in weight_files)

    # Fetch config.json to verify classification labels & architecture
    emit_progress(req_id, "inspect", "Reading config.json...")
    try:
        config_path = hf_hub_download(repo_id=model_id, filename="config.json")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Could not read config.json from '{model_id}': {exc}") from exc

    id2label = config.get("id2label") or {}
    num_labels = len(id2label) or int(config.get("num_labels", 0))
    pipeline_tag = getattr(info, "pipeline_tag", None)

    if pipeline_tag and pipeline_tag != "image-classification" and not id2label:
        raise ValueError(
            f"'{model_id}' has pipeline_tag='{pipeline_tag}', not 'image-classification'."
        )
    if num_labels == 0:
        raise ValueError(
            f"'{model_id}' config.json has no 'id2label' or 'num_labels' for image classification."
        )

    gpu = _gpu_info()
    # Most HF vision weights on Hub are stored in fp32 (4 bytes/param).
    # Estimate fp16/bf16 as ~0.5x of fp32 weight bytes (if > 0).
    base_bytes = raw_weight_bytes if raw_weight_bytes > 0 else 350 * 1024 * 1024
    formats = [
        {
            "dtype": "fp16",
            "label": "FP16 (Half precision — recommended for GPU)",
            "est_vram_mb": _format_mb(base_bytes * 0.5 * 1.20),
            "supported": True,
        },
        {
            "dtype": "bf16",
            "label": "BF16 (BFloat16 — Ampere/Ada+ GPUs)",
            "est_vram_mb": _format_mb(base_bytes * 0.5 * 1.20),
            "supported": gpu["bf16_supported"] or not gpu["available"],
        },
        {
            "dtype": "fp32",
            "label": "FP32 (Full precision — highest accuracy & CPU safe)",
            "est_vram_mb": _format_mb(base_bytes * 1.0 * 1.20),
            "supported": True,
        },
    ]

    return {
        "model_id": model_id,
        "pipeline_tag": pipeline_tag or "image-classification",
        "architectures": config.get("architectures", []),
        "num_labels": num_labels,
        "weight_format": "safetensors" if use_safetensors else "pytorch_bin",
        "download_mb": _format_mb(base_bytes),
        "gpu": gpu,
        "formats": formats,
    }


def _make_tqdm_class(req_id: int) -> type[_BaseTqdm]:
    """Create a silent tqdm subclass that emits throttled NDJSON progress events."""

    class _NdjsonTqdm(_BaseTqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["disable"] = False
            kwargs["file"] = None
            super().__init__(*args, **kwargs)
            self._last_emit = 0.0

        def display(self, msg: str | None = None, pos: int | None = None) -> None:
            # Suppress terminal output so stdout stays pure NDJSON
            pass

        def update(self, n: float | None = 1) -> bool | None:
            res = super().update(n)
            now = time.monotonic()
            if self.total and self.total > 0 and (now - self._last_emit >= 0.25 or self.n >= self.total):
                self._last_emit = now
                pct = min(100, int((self.n / self.total) * 100))
                done_mb = _format_mb(self.n)
                total_mb = _format_mb(self.total)
                desc = (self.desc or "downloading").strip()
                emit_progress(req_id, "download_pct", f"{pct}|{done_mb}|{total_mb}|{desc}")
            return res

    return _NdjsonTqdm


def pull_model(req_id: int, model_id: str, dtype: str = "fp16") -> dict[str, Any]:
    """Download model weights + configs from Hugging Face Hub and register locally."""
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose one of: fp16, bf16, fp32.")

    info = inspect_model(req_id, model_id)
    allow_patterns = [
        "*.json",
        "*.txt",
        "*.safetensors" if info["weight_format"] == "safetensors" else "*.bin",
    ]

    emit_progress(
        req_id,
        "downloading",
        f"Downloading '{model_id}' ({info['download_mb']} MB, {info['weight_format']})...",
    )
    local_path = snapshot_download(
        repo_id=model_id,
        allow_patterns=allow_patterns,
        tqdm_class=_make_tqdm_class(req_id),
    )

    entry = {
        "model_id": model_id,
        "alias": model_id.split("/")[-1],
        "dtype": dtype,
        "local_path": local_path,
        "num_labels": info["num_labels"],
        "download_mb": info["download_mb"],
        "architectures": info["architectures"],
        "weight_format": info["weight_format"],
    }
    save_model_entry(model_id, entry)

    return entry


def _dummy_image_size(processor: Any) -> tuple[int, int]:
    size = getattr(processor, "size", None)
    if isinstance(size, dict):
        if "height" in size and "width" in size:
            return int(size["width"]), int(size["height"])
        if "shortest_edge" in size:
            edge = int(size["shortest_edge"])
            return edge, edge
    elif isinstance(size, int):
        return size, size
    return 224, 224


def load_model(req_id: int, model_query: str, dtype_override: str | None = None) -> dict[str, Any]:
    """Estimate VRAM, place model on GPU or RAM, and run a synthetic smoke test."""
    entry = resolve_model(model_query)
    if entry is None:
        raise ValueError(
            f"Model '{model_query}' is not pulled yet. Run `/pull {model_query}` first."
        )

    target_dtype_str = dtype_override or entry.get("dtype", "fp16")
    if target_dtype_str not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{target_dtype_str}'. Choose fp16, bf16, or fp32.")

    if STATE.model is not None:
        emit_progress(req_id, "unload", f"Unloading previous model '{STATE.model_id}'...")
        STATE.unload()

    # Estimate VRAM requirement from downloaded weight size + 20% activation/context buffer
    base_mb = float(entry.get("download_mb", 350.0))
    scale = 0.5 if target_dtype_str in ("fp16", "bf16") else 1.0
    est_vram_mb = round(base_mb * scale * 1.20, 1)

    gpu = _gpu_info()
    if gpu["available"] and est_vram_mb <= gpu["free_mb"]:
        device = "cuda"
        actual_dtype_str = target_dtype_str
        emit_progress(
            req_id,
            "placement",
            f"VRAM check passed ({est_vram_mb} MB needed <= {gpu['free_mb']} MB free on {gpu['name']}). Loading on GPU ({actual_dtype_str})...",
        )
    else:
        device = "cpu"
        # PyTorch CPU kernels often lack Half/bf16 implementations for LayerNorm/Conv2d
        actual_dtype_str = "fp32"
        reason = (
            f"needs ~{est_vram_mb} MB > {gpu['free_mb']} MB free VRAM"
            if gpu["available"]
            else "no CUDA GPU available"
        )
        emit_progress(
            req_id,
            "placement",
            f"Falling back to RAM/CPU ({reason}). Loading in {actual_dtype_str}...",
        )

    local_path = entry["local_path"]
    if not Path(local_path).exists():
        raise ValueError(
            f"Cached files for '{entry['model_id']}' are missing at '{local_path}'. Run `/pull {entry['model_id']}` again."
        )
    torch_dtype = DTYPE_MAP[actual_dtype_str]

    emit_progress(req_id, "loading", "Loading image processor and model weights...")
    processor = AutoImageProcessor.from_pretrained(local_path, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        local_path,
        dtype=torch_dtype,
        local_files_only=True,
    )
    model.to(device)
    model.eval()

    # Smoke test with dummy RGB image
    emit_progress(req_id, "testing", "Running synthetic smoke test...")
    w, h = _dummy_image_size(processor)
    dummy = Image.new("RGB", (w, h), color=(128, 128, 128))
    t0 = time.perf_counter()
    with torch.inference_mode():
        inputs = processor(images=dummy, return_tensors="pt")
        inputs = {k: v.to(device=device, dtype=torch_dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        outputs = model(**inputs)
        logits = outputs.logits
        if device == "cuda":
            torch.cuda.synchronize()
    smoke_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    num_labels = int(logits.shape[-1])
    vram_used_mb = _format_mb(torch.cuda.memory_allocated()) if device == "cuda" else 0.0

    STATE.model_id = entry["model_id"]
    STATE.model = model
    STATE.processor = processor
    STATE.device = device
    STATE.dtype = actual_dtype_str
    STATE.vram_mb = vram_used_mb
    STATE.num_labels = num_labels
    STATE.smoke_latency_ms = smoke_ms

    return {
        "model_id": STATE.model_id,
        "device": device,
        "dtype": actual_dtype_str,
        "vram_mb": vram_used_mb,
        "est_vram_mb": est_vram_mb,
        "num_labels": num_labels,
        "input_size": [w, h],
        "smoke_latency_ms": smoke_ms,
    }


BATCH_SIZE = 16


def _open_rgb_image(path: Path) -> Image.Image:
    """Open and fully decode an image so corrupted/truncated files fail immediately."""
    with Image.open(path) as img:
        img.load()
        return img.convert("RGB")


def _infer_batch(images: list[Image.Image], top_n: int) -> list[list[dict[str, Any]]]:
    torch_dtype = DTYPE_MAP[STATE.dtype or "fp32"]
    with torch.inference_mode():
        inputs = STATE.processor(images=images, return_tensors="pt")
        inputs = {
            k: v.to(device=STATE.device, dtype=torch_dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        logits = STATE.model(**inputs).logits.float()
        probs = torch.softmax(logits, dim=-1)
        k = max(1, min(int(top_n), probs.shape[-1]))
        top_probs, top_ids = torch.topk(probs, k=k, dim=-1)
        if STATE.device == "cuda":
            torch.cuda.synchronize()

    id2label = getattr(STATE.model.config, "id2label", {}) or {}
    batch_predictions: list[list[dict[str, Any]]] = []
    for row_probs, row_ids in zip(top_probs.tolist(), top_ids.tolist()):
        preds = []
        for prob, cls_id in zip(row_probs, row_ids):
            label = id2label.get(cls_id, id2label.get(str(cls_id), f"class_{cls_id}"))
            preds.append({
                "id": int(cls_id),
                "label": str(label),
                "probability": round(float(prob), 6),
            })
        batch_predictions.append(preds)
    return batch_predictions


def hit_image(
    req_id: int, file_path: str, top_n: int = 5, recursive: bool = False
) -> dict[str, Any]:
    """Run image classification inference on a single image file or a directory batch."""
    if STATE.model is None or STATE.processor is None:
        raise ValueError("No model is currently loaded. Run `/load <model_name>` first.")

    resolved = Path(file_path).expanduser()
    if not resolved.exists():
        raise ValueError(f"Path not found: '{resolved}'")

    if resolved.is_file():
        try:
            image = _open_rgb_image(resolved)
        except Exception as exc:
            raise ValueError(f"Failed to open image '{resolved}': {exc}") from exc

        t0 = time.perf_counter()
        batch_preds = _infer_batch([image], top_n)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model_id": STATE.model_id,
            "target": str(resolved),
            "is_batch": False,
            "device": STATE.device,
            "latency_ms": latency_ms,
            "results": [{"file_path": str(resolved), "predictions": batch_preds[0]}],
            "skipped": [],
        }

    if not resolved.is_dir():
        raise ValueError(f"Path is neither a regular file nor a directory: '{resolved}'")

    if recursive:
        candidates = sorted(
            p
            for p in resolved.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(resolved).parts)
        )
    else:
        candidates = sorted(
            p for p in resolved.iterdir() if p.is_file() and not p.name.startswith(".")
        )
    if not candidates:
        raise ValueError(f"No files found in directory: '{resolved}'")

    emit_progress(req_id, "batch", f"Scanning {len(candidates)} file(s) in '{resolved}'...")
    valid_items: list[tuple[Path, Image.Image]] = []
    skipped: list[dict[str, str]] = []

    for p in candidates:
        try:
            valid_items.append((p, _open_rgb_image(p)))
        except Exception as exc:
            reason = str(exc) or exc.__class__.__name__
            skipped.append({"file_path": str(p), "reason": reason})
            emit_progress(req_id, "warn", f"Skipped '{p.name}': {reason}")

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for start in range(0, len(valid_items), BATCH_SIZE):
        chunk = valid_items[start : start + BATCH_SIZE]
        emit_progress(
            req_id,
            "batch",
            f"Running inference on images {start + 1}-{start + len(chunk)} of {len(valid_items)}...",
        )
        try:
            chunk_preds = _infer_batch([img for _, img in chunk], top_n)
            for (p, _), preds in zip(chunk, chunk_preds):
                results.append({"file_path": str(p), "predictions": preds})
        except Exception:
            # Isolate any per-image failure so one bad image never aborts the batch
            for p, img in chunk:
                try:
                    single_preds = _infer_batch([img], top_n)[0]
                    results.append({"file_path": str(p), "predictions": single_preds})
                except Exception as exc:
                    reason = str(exc) or exc.__class__.__name__
                    skipped.append({"file_path": str(p), "reason": reason})
                    emit_progress(req_id, "warn", f"Skipped '{p.name}': {reason}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "model_id": STATE.model_id,
        "target": str(resolved),
        "is_batch": True,
        "device": STATE.device,
        "latency_ms": latency_ms,
        "results": results,
        "skipped": skipped,
    }


def get_list() -> dict[str, Any]:
    return {
        "models": list_models(),
        "loaded_model": STATE.model_id,
    }


def get_status() -> dict[str, Any]:
    return {
        "loaded": STATE.model is not None,
        "model_id": STATE.model_id,
        "device": STATE.device,
        "dtype": STATE.dtype,
        "vram_mb": STATE.vram_mb,
        "num_labels": STATE.num_labels,
        "smoke_latency_ms": STATE.smoke_latency_ms,
        "gpu": _gpu_info(),
    }


def get_doctor() -> dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "pillow_version": PIL.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": _gpu_info(),
        "registry_path": str(REGISTRY_PATH),
        "pulled_models": len(list_models()),
    }


def delete_model(req_id: int, model_query: str) -> dict[str, Any]:
    """Delete a pulled model from disk cache and local registry (unloading first if active)."""
    entry = resolve_model(model_query)
    if entry is None:
        raise ValueError(f"Model '{model_query}' not found in local registry.")

    model_id = entry["model_id"]
    was_loaded = STATE.model_id == model_id
    if was_loaded:
        emit_progress(req_id, "unload", f"Unloading active model '{model_id}'...")
        STATE.unload()

    local_path = Path(entry["local_path"])
    # Hugging Face cache stores blobs under .../models--org--name/blobs while snapshot_download
    # returns .../models--org--name/snapshots/<rev>. Delete the repo cache root to free all blobs.
    target_to_delete = local_path
    if local_path.parent.name == "snapshots" and local_path.parent.parent.name.startswith("models--"):
        target_to_delete = local_path.parent.parent

    if target_to_delete.exists():
        emit_progress(req_id, "delete", f"Removing cached files at '{target_to_delete}'...")
        shutil.rmtree(target_to_delete, ignore_errors=True)

    remove_model_entry(model_id)
    return {
        "model_id": model_id,
        "alias": entry.get("alias", model_id.split("/")[-1]),
        "freed_mb": float(entry.get("download_mb", 0.0)),
        "was_loaded": was_loaded,
    }
