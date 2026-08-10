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

    EXAONE은 trust_remote_code=True로 로드되는 커스텀 모델링 코드
    (configuration_exaone.py, modeling_exaone.py 등, 섹션 2 참조)에 의존한다.
    save_pretrained()가 이 파일들을 병합 모델 디렉터리에 자동으로 복사하는지는
    허브 repo-id 로드 경로에서 확실히 보장되지 않으므로, 커밋 고정(COMMIT)
    스냅샷에서 *.py 파일을 직접 찾아 명시적으로 복사한다. 이래야 세큐리티·코드
    등 파생 모델이 이 병합 모델을 trust_remote_code=True로 재로드할 때
    허브 재접속 없이 항상 성공한다.

사용법:
    cd /workspace/AIB
    export HF_HUB_ENABLE_HF_TRANSFER=0
    mkdir -p /workspace/logs
    nohup python -u dataset/core/scripts/CORES05.py >> /workspace/logs/merge.log 2>&1 &
    tail -f /workspace/logs/merge.log

    # -u 와 >> 의 이유는 CORES04.py 사용법 주석 참조.
    # 이 스크립트는 재개 기능이 없으므로(README 섹션 9-(2) 주의) 중간에 끊기면
    #   처음부터 다시 해야 한다. 로그가 실시간으로 보여야 진행 상황을 판단할 수 있다.
"""

import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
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

    # 커스텀 코드 파일 명시적 복사 (trust_remote_code 로드에 필요, 위 [주의] 참조).
    # save_pretrained()의 자동 복사 여부에 기대지 않고, 커밋 고정 스냅샷에서
    # *.py를 직접 가져와 병합 모델 디렉터리에 넣는다.
    print("커스텀 모델링 코드 복사 중 (commit 고정 스냅샷)...")
    snapshot_dir = Path(snapshot_download(
        repo_id=MODEL_NAME, revision=COMMIT, allow_patterns=["*.py"]
    ))
    copied = []
    for py_file in snapshot_dir.glob("*.py"):
        shutil.copy2(py_file, args.output / py_file.name)
        copied.append(py_file.name)
    if not copied:
        raise SystemExit(
            f"커스텀 코드(.py) 파일을 스냅샷에서 찾지 못했습니다: {snapshot_dir}\n"
            f"병합 모델이 trust_remote_code로 재로드되지 않을 수 있으니 먼저 확인하십시오."
        )
    print(f"  복사됨: {', '.join(sorted(copied))}")

    # config.json의 auto_map을 로컬 모듈 참조로 바꾼다.
    # save_pretrained()는 허브에서 로드한 모델의 auto_map을
    # "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct--configuration_exaone.ExaoneConfig"
    # 형태로 기록한다. transformers는 값에 "--"가 있으면 앞부분을 리포 ID로
    # 해석해 허브에서 커스텀 코드를 새로 내려받으므로, 바로 위에서 복사한
    # 로컬 *.py가 무시되고 커밋 고정(COMMIT)이 무력화된다. 그러면 파생 모델
    # 로드 시 허브 최신 코드가 끌려와 섹션 2-(1)의 ImportError가 재발한다.
    # 접두사를 떼어 로컬 파일을 쓰도록 만든다.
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

    print("\n완료: 병합 모델 →", args.output)
    print("이 경로가 모든 파생 모델(세큐리티·코드 등)의 공통 베이스입니다.")
    print("원본 어댑터는", args.adapter, "에 보존됩니다.")
    print("\n다음 단계: SECUS04.py 로 세큐리티 학습 (이 병합 모델 위에서)")


if __name__ == "__main__":
    main()