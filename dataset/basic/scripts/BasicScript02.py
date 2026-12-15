"""
[BasicScript02] AIB basic(기본 모델) QLoRA 학습

실행 위치: Runpod A40 (GPU 필요)
입력:  dataset/basic/processed/train.jsonl, valid.jsonl (dataset.zip을 풀어서)
출력:  /workspace/AIB-1.1-7.8B-ckpt/  체크포인트 (중단되면 여기서 이어 학습)
       /workspace/AIB-1.1-7.8B-LoRA/  최종 어댑터
다음:  BasicScript03 (병합)

사용법:
    cd /workspace/AIB/dataset/basic/processed && unzip -o dataset.zip
    cd /workspace/AIB && mkdir -p /workspace/logs
    nohup python -u dataset/basic/scripts/BasicScript02.py >> /workspace/logs/basic.log 2>&1 &
    tail -f /workspace/logs/basic.log

    -u  : 빼면 로그가 8KB씩 묶여 늦게 찍히고, 프로세스가 죽으면 버퍼째 사라진다.
    >>  : 이어 학습할 때 이전 로그를 지우지 않는다.
    같은 명령을 다시 실행하면 마지막 체크포인트에서 이어진다.

학습 조건 (AIB 1.0(구 AIB-Core) 대비 바뀐 점에 ★)
    ★ 시스템 프롬프트: 에이브 정체성 문장 (aib/prompts.py BASIC_SYSTEM)
      이전에는 "You are EXAONE model from LG AI Research"를 6만 건 전부에 붙였다.
    ★ 손실: 어시스턴트 응답 토큰에만 (aib/training.py)
    ★ 데이터: 원문 단위 분리, 요약 원문 정상화, 판정 과제 제외 (BasicScript01)
    그 밖의 값(LoRA, 학습률, 배치, 길이, epoch)은 이전과 같다.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402
from aib.prompts import BASIC_SYSTEM, basic_user  # noqa: E402
from aib.training import TrainSettings, run  # noqa: E402

DATA = REPO / "dataset" / "basic" / "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=config.BASIC_NAME,
                    help="산출물 이름. 실험마다 바꾸면 체크포인트·어댑터 폴더가 섞이지 않는다")
    ap.add_argument("--train", type=Path, default=DATA / "train.jsonl")
    ap.add_argument("--valid", type=Path, default=DATA / "valid.jsonl")
    ap.add_argument("--epochs", type=float, default=1)
    args = ap.parse_args()

    run(TrainSettings(
        base_model=config.BASE_MODEL,
        system_prompt=BASIC_SYSTEM,
        build_user=basic_user,
        train_file=args.train,
        valid_file=args.valid,
        ckpt_dir=config.ckpt_dir(args.name),
        adapter_dir=config.adapter_dir(args.name),
        epochs=args.epochs,
        learning_rate=2e-4,
        batch_size=2,
        grad_accum=8,                # 실질 배치 16
        eval_batch_size=4,
        max_seq_length=2048,
    ))
    print("다음 단계: BasicScript03.py (병합)")


if __name__ == "__main__":
    main()
