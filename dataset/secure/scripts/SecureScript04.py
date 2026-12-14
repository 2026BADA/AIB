"""
[SecureScript04] 에이브 세큐어 QLoRA 학습

실행 위치: Runpod A40 (GPU 필요)
입력:  /workspace/AIB-Basic-7.8B (BasicScript03 병합 모델, 읽기만 한다)
       dataset/secure/processed/train.jsonl, valid.jsonl (dataset.zip을 풀어서)
       test.jsonl은 평가 전용이라 학습에 쓰지 않는다.
출력:  /workspace/AIB-Secure-7.8B-ckpt/, /workspace/AIB-Secure-7.8B-LoRA/
다음:  SecureScript05 (병합)

학습 전 확인 (로컬):
    SecureScript03이 만든 dataset/secure/interim/reports/comprehensive_audit.json의
    passed 값을 확인한다. interim/은 git으로 추적하지 않아 Runpod에는 없다.
    2026-07-15 기준 passed: false의 원인 3건은 모두 희귀 피싱 유형의 표본 부족이며
    코드 결함이 아니어서 학습을 진행하기로 했다. 해당 유형의 평가 신뢰도는 낮다.

사용법:
    cd /workspace/AIB/dataset/secure/processed && unzip -o dataset.zip
    cd /workspace/AIB && mkdir -p /workspace/logs
    nohup python -u dataset/secure/scripts/SecureScript04.py >> /workspace/logs/secure.log 2>&1 &

    같은 명령을 다시 실행하면 마지막 체크포인트에서 이어진다.

학습 조건: 손실은 응답 토큰에만 건다(aib/training.py, 베이직과 같음).
    학습률은 베이직의 절반(1e-4)으로 낮춰 베이직 능력 소실을 줄인다.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402
from aib.prompts import SECURE_SYSTEM, secure_user  # noqa: E402
from aib.training import TrainSettings, run  # noqa: E402

DATA = REPO / "dataset" / "secure" / "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(config.merged_dir(config.BASIC_NAME)),
                    help="베이직 병합 모델 폴더")
    ap.add_argument("--name", default=config.SECURE_NAME)
    args = ap.parse_args()

    if not Path(args.base).is_dir():
        raise SystemExit(f"베이직 병합 모델이 없습니다: {args.base}\n"
                         "BasicScript02 → BasicScript03을 먼저 실행하십시오.")

    run(TrainSettings(
        base_model=args.base,
        system_prompt=SECURE_SYSTEM,
        build_user=secure_user,
        train_file=DATA / "train.jsonl",
        valid_file=DATA / "valid.jsonl",
        ckpt_dir=config.ckpt_dir(args.name),
        adapter_dir=config.adapter_dir(args.name),
        epochs=2,
        learning_rate=1e-4,
        batch_size=4,
        grad_accum=4,                # 실질 배치 16
        eval_batch_size=8,
        max_seq_length=1024,         # 문자 메시지는 짧다
    ))
    print("다음 단계: SecureScript05.py (병합)")


if __name__ == "__main__":
    main()
