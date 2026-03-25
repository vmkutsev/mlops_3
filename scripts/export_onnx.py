import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

os.environ.setdefault("TORCHVISION_DISABLE_NMS_OP", "1")

from transformers import AutoModel, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import LOCAL_MODEL_DIR, MAX_LENGTH, ONNX_MODEL_PATH


class ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(  # type: ignore[override]
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=False,
        )
        return outputs[0]


def main() -> None:
    ONNX_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
    model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR))
    model.eval()
    wrapper = ExportWrapper(model)
    wrapper.eval()

    dummy = tokenizer(
        ["categorize: тестовый запрос"],
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    if "token_type_ids" not in dummy:
        dummy["token_type_ids"] = torch.zeros_like(dummy["input_ids"])

    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "token_type_ids": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    }

    torch.onnx.export(
        wrapper,
        (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
        f=str(ONNX_MODEL_PATH),
        input_names=input_names,
        output_names=["last_hidden_state"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print(f"ONNX model saved to: {ONNX_MODEL_PATH}")


if __name__ == "__main__":
    main()
