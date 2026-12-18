"""Batched 1024-dimensional dense embeddings shared within each process."""

import math
import os
from functools import lru_cache
from threading import Lock

import httpx

from app.rag.config import DIMENSIONS, Settings

_load_lock = Lock()


def download(cfg: Settings) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=cfg.model, revision=cfg.revision,
        allow_patterns=["onnx/model.onnx", "onnx/model.onnx_data", "onnx/Constant_7_attr__value", "onnx/tokenizer.json"],
    )


@lru_cache(maxsize=1)
def _local(model: str, revision: str):
    from pathlib import Path

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = Path(hf_hub_download(
        repo_id=model, revision=revision, filename="onnx/model.onnx", local_files_only=True,
    )).parent
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=768)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    runtime = ort.InferenceSession(str(path / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    return tokenizer, runtime


def embed(cfg: Settings, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if cfg.provider == "local":
        import numpy as np

        with _load_lock:
            tokenizer, runtime = _local(cfg.model, cfg.revision)
            rows = []
            for start in range(0, len(texts), 8):
                tokens = tokenizer.encode_batch(texts[start:start + 8])
                dense = runtime.run(["sentence_embedding"], {
                    "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
                    "attention_mask": np.asarray([token.attention_mask for token in tokens], dtype=np.int64),
                })[0]
                rows.extend(dense.tolist())
    else:
        # Only use an embedding endpoint explicitly configured for this purpose;
        # the Groq chat URL and credentials are never reused here.
        response = httpx.post(
            f"{cfg.endpoint}/embeddings", headers={"Authorization": f"Bearer {cfg.api_key}"},
            json={"model": cfg.model, "input": texts}, timeout=cfg.timeout,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("Embedding provider returned invalid batch indices.")
        rows = [item["embedding"] for item in data]
    if len(rows) != len(texts) or any(
        len(row) != DIMENSIONS or not all(math.isfinite(v) for v in row) or not any(row)
        for row in rows
    ):
        raise ValueError("Embedding output must contain nonzero finite 1024-dimensional vectors.")
    return rows
