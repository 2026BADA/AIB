"""토크나이저·모델·플러그인 로드.

허브의 EXAONE이면 커밋을 자동으로 고정하고, 그 밖(에이브 기본 모델 저장소, 로컬 폴더)은 그대로 읽는다.
"""

import os

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
# Runpod에서는 허브 캐시를 볼륨(/workspace)에 둔다. 컨테이너 디스크는 작고 Pod을 재시작하면
# 지워지므로, 여기 두지 않으면 15.6GB 베이스를 매번 다시 받거나 디스크가 찬다.
if os.path.isdir("/workspace"):
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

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


def attach_plugins(model, plugins: dict):
    """기본 모델에 플러그인(LoRA 어댑터)을 병합하지 않고 붙인다.

    plugins: {구분명: 어댑터 경로 또는 허브 ID}. 예) {"secure": "BADA-AI/AIB-1.1-Secure-LoRA"}
    반환값은 PeftModel이다. 쓸 플러그인은 use_plugin()으로 고른다.
    """
    from peft import PeftModel
    names = list(plugins)
    model = PeftModel.from_pretrained(model, str(plugins[names[0]]), adapter_name=names[0])
    for name in names[1:]:
        model.load_adapter(str(plugins[name]), adapter_name=name)
    return model


def use_plugin(model, plugin):
    """생성 전에 호출한다. plugin이 None이면 모든 플러그인을 끈 기본 모델 그대로 쓴다.

    반환값은 with 문에 쓰는 컨텍스트다.
        with use_plugin(model, "secure"):
            model.generate(...)
    """
    import contextlib
    if not hasattr(model, "peft_config"):          # 플러그인을 하나도 붙이지 않은 기본 모델
        if plugin is not None:
            raise ValueError(f"플러그인이 붙어 있지 않습니다: {plugin}")
        return contextlib.nullcontext()
    if plugin is None:
        return model.disable_adapter()
    model.set_adapter(plugin)
    return contextlib.nullcontext()
