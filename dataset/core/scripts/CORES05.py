"""
에이브 코어 어댑터 병합 스크립트
관련 문서: AIB 개발 마크다운 섹션 1-(1), 섹션 9 Step 3

실행 위치: Runpod (GPU 권장, CPU도 가능하나 느림)
입력: /workspace/aib-core-adapter (CORES04 학습 결과)
출력: /workspace/aib-core-merged (병합 모델 = 파생 모델 공통 베이스)

역할:
    코어 LoRA 어댑터를 베이스 모델 가중치에 병합하여 하나의 완결된 모델을
    만든다. 이 병합 모델이 세큐리티·코드 등 모든 파생 모델의 공통 출발점이
    된다. 각 파생 모델은 이 모델을 복제하지 않고 읽어서 그 위에 자신의
    어댑터를 학습한다(섹션 1-(1) 보존 원칙).

주의:
    병합은 양자화되지 않은 상태에서 수행해야 정확하다. 따라서 4bit가 아닌
    bfloat16으로 베이스를 로드한다. A40 48GB에서 7.8B bf16 로드는 약 16GB로
    문제없다.

사용법:
    cd /workspace/AIB
    export HF_HUB_ENABLE_HF_TRANSFER=0
    python dataset/core/scripts/CORES05.py
"""

import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
COMMIT = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

ADAPTER_DIR = "/workspace/aib-core-adapter"
MERGED_DIR = "/workspace/aib-core-merged"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER_DIR, type=Path)
    ap.add_argument("--output", default=MERGED_DIR, type=Path)
    args = ap.parse_args()

    if not args.adapter.exists():
        raise SystemExit(
            f"어댑터가 없습니다: {args.adapter}\n"
            f"CORES04.py 학습을 먼저 완료하십시오."
        )

    print("베이스 모델 로드 중 (bf16, 병합용 비양자화)...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        revision=COMMIT,
    )

    print("코어 어댑터 적용 중...")
    model = PeftModel.from_pretrained(base, str(args.adapter))

    print("병합 중 (merge_and_unload)...")
    model = model.merge_and_unload()

    print(f"병합 모델 저장 중 → {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output), safe_serialization=True)

    # 토크나이저도 함께 저장 (파생 모델이 바로 사용 가능하도록)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, revision=COMMIT
    )
    tokenizer.save_pretrained(str(args.output))

    # 커스텀 코드 파일도 복사 (trust_remote_code 로드에 필요)
    print("\n완료: 병합 모델 →", args.output)
    print("이 경로가 모든 파생 모델(세큐리티·코드 등)의 공통 베이스입니다.")
    print("원본 어댑터는", args.adapter, "에 보존됩니다.")
    print("\n다음 단계: SECUS01.py 로 세큐리티 학습 (이 병합 모델 위에서)")


if __name__ == "__main__":
    main()