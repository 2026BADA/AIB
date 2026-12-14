"""
학습 전 환경 점검 (수 분)

Pod을 새로 띄운 직후, 수 시간짜리 학습(BasicScript02/SecureScript04)을 시작하기 전에
아래 세 가지를 확인한다. 하나라도 틀리면 멈춘다.

    1. 4bit 로드 (약 5.2GB)
    2. LoRA 부착 (학습 파라미터 41,943,040개)
    3. 응답 토큰에만 손실이 걸리는지 (aib/training.encode)
       - 손실 구간을 디코딩하면 정확히 '응답 + 턴 종료 토큰'이어야 한다.

사용법:
    cd /workspace/AIB
    python -u ops/smoke.py 2>&1 | tee -a /workspace/logs/ops/smoke.log
"""

import os
import sys
from pathlib import Path

# 캐시를 볼륨에 두어 Pod을 재시작해도 15.6GB를 다시 받지 않는다.
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aib import config  # noqa: E402
from aib.modeling import load_model, load_tokenizer  # noqa: E402
from aib.prompts import BASIC_SYSTEM  # noqa: E402
from aib.training import IGNORE, attach_lora, encode  # noqa: E402


def check_masking(tokenizer):
    answer = "에이브는 자료를 요약하고 질문에 답하는 한국어 AI 어시스턴트입니다."
    item = encode(tokenizer, BASIC_SYSTEM, "자기소개 해 줘.", answer, 2048)
    loss_ids = [t for t in item["labels"] if t != IGNORE]
    n_prompt = len(item["labels"]) - len(loss_ids)
    decoded = tokenizer.decode(loss_ids)
    print(f"프롬프트 {n_prompt}토큰(손실 제외) / 응답 {len(loss_ids)}토큰(손실 대상)")
    print(f"손실 구간: {decoded!r}")
    if not decoded.startswith(answer) or tokenizer.eos_token not in decoded:
        raise SystemExit("손실 구간이 '응답 + 턴 종료 토큰'이 아닙니다. 채팅 템플릿을 확인하십시오.")


def main():
    tokenizer = load_tokenizer(config.BASE_MODEL)
    check_masking(tokenizer)

    model = load_model(config.BASE_MODEL, precision="4bit")
    print("4bit 로드:", round(model.get_memory_footprint() / 1e9, 2), "GB")
    model = attach_lora(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != config.EXPECTED_TRAINABLE_PARAMS:
        raise SystemExit("LoRA가 일부 모듈에만 붙었습니다. config.LORA_TARGET_MODULES를 확인하십시오.")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
