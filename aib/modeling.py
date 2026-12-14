"""토크나이저·모델 로드.

허브의 EXAONE이면 커밋을 자동으로 고정하고, 로컬 폴더(병합 모델)면 그대로 읽는다.
"""

import os

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from aib.config import BASE_MODEL, BASE_REVISION  # noqa: E402


def revision_for(model_path) -> str:
    """허브의 EXAONE 베이스면 고정 커밋, 그 밖에는 None(기본값)."""
    return BASE_REVISION if str(model_path) == BASE_MODEL else None


def load_tokenizer(model_path, padding_side: str = "right"):
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, revision=revision_for(model_path)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_model(model_path, precision: str = "bf16"):
    """precision: "bf16"(원본 정밀도) 또는 "4bit"(NF4 양자화, QLoRA 학습용)."""
    kwargs = dict(
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        revision=revision_for(model_path),
    )
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif precision != "bf16":
        raise ValueError(f"precision은 bf16 또는 4bit: {precision}")
    return AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
