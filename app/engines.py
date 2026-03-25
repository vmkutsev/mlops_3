from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from onnxruntime import InferenceSession, SessionOptions

os.environ.setdefault("TORCHVISION_DISABLE_NMS_OP", "1")

from transformers import AutoModel, AutoTokenizer

from app.config import LOCAL_MODEL_DIR, MAX_LENGTH, ONNX_MODEL_PATH


def mean_pool_torch(hidden_state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = hidden_state * mask.unsqueeze(-1).float()
    return masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).float()


def mean_pool_numpy(hidden_state: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = hidden_state * mask[:, :, None].astype(np.float32)
    return masked.sum(axis=1) / np.clip(mask.sum(axis=1, keepdims=True), a_min=1, a_max=None)


@dataclass
class BaselineEngine:
    tokenizer: Any
    model: Any

    @classmethod
    def from_local_model(cls) -> "BaselineEngine":
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
        model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR))
        model.eval()
        return cls(tokenizer=tokenizer, model=model)

    @torch.no_grad()
    def embed(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        encoded = self.tokenizer(
            texts,
            max_length=MAX_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        outputs = self.model(**encoded)
        pooled = mean_pool_torch(outputs.last_hidden_state, encoded["attention_mask"])
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled.cpu().tolist()


@dataclass
class OnnxEngine:
    tokenizer: Any
    session: InferenceSession

    @classmethod
    def from_local_model(cls) -> "OnnxEngine":
        if not ONNX_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {ONNX_MODEL_PATH}. Run scripts/export_onnx.py first."
            )
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
        options = SessionOptions()
        options.intra_op_num_threads = 1
        session = InferenceSession(str(ONNX_MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])
        return cls(tokenizer=tokenizer, session=session)

    def embed(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        encoded = self.tokenizer(
            texts,
            max_length=MAX_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="np",
        )
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = np.zeros_like(encoded["input_ids"], dtype=np.int64)

        outputs = self.session.run(
            None,
            {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
                "token_type_ids": token_type_ids.astype(np.int64),
            },
        )
        pooled = mean_pool_numpy(outputs[0], encoded["attention_mask"])
        if normalize:
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norm, a_min=1e-12, a_max=None)
        return pooled.tolist()
