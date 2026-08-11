"""
에이브 세큐리티 어댑터 병합 스크립트
관련 문서: AIB 개발 마크다운 섹션 1-(1), 섹션 9-(4) Step 5, 섹션 11-(1)

실행 위치: Runpod (GPU 권장, CPU도 가능하나 느림)
입력: /workspace/AIB-Core-7.8B (에이브 코어 = 베이스, 읽기 전용)
      /workspace/AIB-Security-7.8B-LoRA (SECUS04 학습 결과)
출력: /workspace/AIB-Security-7.8B (병합 모델 = 에이브 세큐리티 완성본)

CORES05와 무엇이 다른가:
    CORES05는 허브의 EXAONE을 `revision=COMMIT`으로 고정해 내려받아 베이스로
    쓴다. 이 스크립트는 베이스가 허브가 아니라 **로컬의 에이브 코어**다
    (섹션 11-(1) 산출물 구조 참조). 그래서 세 가지가 달라진다.

    1. revision 고정이 필요 없다. 로컬 디렉터리는 이미 특정 시점의 산출물이다.
    2. 커스텀 모델링 코드(*.py)를 허브 스냅샷이 아니라 베이스 디렉터리에서
       복사한다. CORES05가 이미 커밋 고정 스냅샷에서 가져다 둔 것이다.
    3. auto_map은 CORES05가 이미 로컬 참조로 바꿔놓았으므로 그대로 승계된다.
       다만 승계가 실제로 이루어졌는지 저장 후 검증한다 -- 여기서 "--" 접두사가
       되살아나면 파생 모델이 허브 최신 코드를 끌어와 섹션 2-(1)의 ImportError가
       재발한다.

주의:
    병합은 양자화되지 않은 상태에서 수행해야 정확하다. 학습은 4bit로 했지만
    병합은 bf16으로 한다(CORES05와 동일 방침).

    CPU 실행 시 GPU 대비 수 배 느리지만, 병합은 학습이 아니라 가중치 덧셈이므로
    완료된다. 시스템 메모리는 bf16 기준 약 16GB + 저장 버퍼가 필요하다.

사용법:
    # 0. (필수 선행) SECUS04 학습이 끝나 어댑터가 있어야 한다.

    cd /workspace/AIB
    export HF_HUB_ENABLE_HF_TRANSFER=0
    mkdir -p /workspace/logs
    nohup python -u dataset/security/scripts/SECUS05.py >> /workspace/logs/merge.log 2>&1 &
    tail -f /workspace/logs/merge.log

    # -u 와 >> 의 이유는 CORES04.py 사용법 주석 참조.
    # 이 스크립트는 재개 기능이 없다. 중간에 끊기면 처음부터 다시 해야 한다.
"""

import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_DIR = "/workspace/AIB-Core-7.8B"
ADAPTER_DIR = "/workspace/AIB-Security-7.8B-LoRA"
MERGED_DIR = "/workspace/AIB-Security-7.8B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DIR, type=Path,
                    help="에이브 코어 병합 모델 위치 (CORES05 산출물)")
    ap.add_argument("--adapter", default=ADAPTER_DIR, type=Path,
                    help="세큐리티 LoRA 어댑터 위치 (SECUS04 산출물)")
    ap.add_argument("--output", default=MERGED_DIR, type=Path)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="CPU에서 bf16 연산이 문제되면 float32로 올린다(메모리 2배)")
    args = ap.parse_args()

    if not args.base.is_dir():
        raise SystemExit(
            f"베이스 모델이 없습니다: {args.base}\n"
            f"CORES04.py -> CORES05.py를 먼저 실행해 에이브 코어를 만드십시오."
        )
    if not args.adapter.is_dir():
        raise SystemExit(
            f"어댑터가 없습니다: {args.adapter}\n"
            f"SECUS04.py 학습을 먼저 완료하십시오."
        )

    dtype = getattr(torch, args.dtype)
    print(f"베이스(에이브 코어) 로드 중 ({args.dtype}, 병합용 비양자화)...")
    print(f"  {args.base}")
    base = AutoModelForCausalLM.from_pretrained(
        str(args.base),
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto",
    )

    print("세큐리티 어댑터 적용 중...")
    model = PeftModel.from_pretrained(base, str(args.adapter))

    print("병합 중 (merge_and_unload)...")
    model = model.merge_and_unload()

    print(f"병합 모델 저장 중 → {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.base), trust_remote_code=True)
    tokenizer.save_pretrained(str(args.output))

    # 커스텀 모델링 코드를 베이스에서 복사한다. CORES05가 커밋 고정 스냅샷에서
    # 가져다 둔 파일이므로, 여기서는 허브에 다시 접속하지 않는다.
    print("커스텀 모델링 코드 복사 중 (베이스에서)...")
    copied = []
    for py_file in args.base.glob("*.py"):
        shutil.copy2(py_file, args.output / py_file.name)
        copied.append(py_file.name)
    if not copied:
        raise SystemExit(
            f"커스텀 코드(.py)를 베이스에서 찾지 못했습니다: {args.base}\n"
            f"CORES05가 복사 단계를 마쳤는지 확인하십시오(로그의 '복사됨: ...')."
        )
    print(f"  복사됨: {', '.join(sorted(copied))}")

    # auto_map이 로컬 참조인지 검증한다(섹션 2-(1)).
    # 값에 "--"가 있으면 transformers가 앞부분을 리포 ID로 해석해 허브에서
    # 커스텀 코드를 새로 내려받고, 방금 복사한 로컬 *.py가 무시된다.
    config_path = args.output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    auto_map = config.get("auto_map", {})
    localized = {k: v.split("--")[-1] for k, v in auto_map.items()}
    if localized != auto_map:
        config["auto_map"] = localized
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("  auto_map 로컬 참조로 수정됨 (허브 재다운로드 차단)")
    else:
        print("  auto_map 로컬 참조 확인됨")

    print("\n완료: 병합 모델 →", args.output)
    print("베이스(에이브 코어)는", args.base, "에 그대로 보존됩니다.")
    print("원본 어댑터는", args.adapter, "에 보존됩니다.")
    print("\n다음 단계: ops/upload_hf.py 로 허브 업로드 (섹션 11-(2))")


if __name__ == "__main__":
    main()
