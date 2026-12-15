"""
[SecureScript04] 세큐어 플러그인 학습 (QLoRA)

실행 위치: Runpod H100 (GPU 필요)
입력:  /workspace/AIB-1.1-7.8B   AIB 1.1 기본 모델 (BasicScript03 결과, 읽기만 한다)
       dataset/secure/processed/1.0/train.jsonl, valid.jsonl (dataset.zip을 풀어서)
       test.jsonl은 평가 전용이라 학습에 쓰지 않는다.
출력:  /workspace/AIB-1.1-Secure-ckpt/  체크포인트
       /workspace/AIB-1.1-Secure-LoRA/  플러그인 (이것이 최종 산출물이다)
다음:  eval/EvalScript02.py --tasks secure --plugin ..., ops/hub.py models

플러그인은 기본 모델에 병합하지 않는다. 쓰는 쪽에서 기본 모델을 한 번 올리고 필요한 플러그인만
붙였다 뗐다 한다(aib/modeling.attach_plugins). 그래서 병합 스크립트가 없다.
플러그인은 학습한 기본 모델 버전에서만 동작한다. 기본 모델이 1.2로 바뀌면 다시 학습한다.

학습 전 확인 (로컬):
    SecureScript03이 만든 dataset/secure/interim/reports/comprehensive_audit.json의
    passed 값을 확인한다. interim/은 git으로 추적하지 않아 Runpod에는 없다.
    2026-07-15 기준 passed: false의 원인 3건은 모두 희귀 피싱 유형의 표본 부족이며
    코드 결함이 아니어서 학습을 진행하기로 했다. 해당 유형의 평가 신뢰도는 낮다.

사용법:
    보통은 ops/pipeline.sh d100 --secure가 d100 병합 직후 실행한다 (자동 재개, 평가·업로드까지).
    직접 실행할 때 (데이터는 dataset.zip을 먼저 푼다):
        cd /workspace/AIB
        nohup python -u dataset/secure/scripts/SecureScript04.py >> /workspace/logs/secure.log 2>&1 &

    같은 명령을 다시 실행하면 마지막 체크포인트에서 이어진다.

학습 조건: 손실은 응답 토큰에만 건다(aib/training.py, 기본 모델과 같음).
    학습률은 기본 모델의 절반(1e-4)으로 낮춘다.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402
from aib.prompts import PLUGIN_PROMPTS  # noqa: E402
from aib.training import TrainSettings, run  # noqa: E402

PLUGIN = "secure"
DATA = config.data_dir("secure")  # dataset/secure/processed/1.0/ (1.0 데이터 그대로 사용)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(config.merged_dir(config.BASIC_NAME)),
                    help="기본 모델 폴더 또는 허브 ID (예: BADA-AI/AIB-1.1-7.8B)")
    args = ap.parse_args()

    is_local_path = args.base.startswith(("/", ".")) or Path(args.base).exists()
    if is_local_path and not Path(args.base).is_dir():
        raise SystemExit(f"기본 모델이 없습니다: {args.base}\n"
                         "BasicScript02 → BasicScript03을 먼저 실행하거나, 허브 ID를 --base로 주십시오.")

    prompts = PLUGIN_PROMPTS[PLUGIN]
    name = config.plugin_name(PLUGIN)
    run(TrainSettings(
        base_model=args.base,
        system_prompt=prompts["system"],
        build_user=prompts["build_user"],
        train_file=DATA / "train.jsonl",
        valid_file=DATA / "valid.jsonl",
        ckpt_dir=config.ckpt_dir(name),
        adapter_dir=config.adapter_dir(name),
        epochs=2,
        learning_rate=1e-4,
        batch_size=4,
        grad_accum=4,                # 실질 배치 16
        eval_batch_size=8,
        max_seq_length=1024,         # 문자 메시지는 짧다
        load_best=True,              # 2 epoch라 과적합되면 eval_loss가 가장 낮던 지점을 쓴다
    ))
    print(f"다음 단계: python eval/EvalScript02.py --out results/{config.AIB_VERSION} --tasks secure "
          f"--model {args.base} --plugin {config.adapter_dir(name)} --alias AIB-{config.AIB_VERSION}+Secure")


if __name__ == "__main__":
    main()
