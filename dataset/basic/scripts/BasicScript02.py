"""
[BasicScript02] AIB basic(기본 모델) QLoRA 학습

실행 위치: Runpod A40 (GPU 필요)
입력:  dataset/basic/processed/1.1/train.jsonl, valid.jsonl (dataset.zip을 풀어서)
출력:  /workspace/{모델명}-ckpt/  체크포인트 (중단되면 여기서 이어 학습)
       /workspace/{모델명}-LoRA/  최종 어댑터
       모델명은 규모에 따라 정해진다 (aib/config.py scale_name).
         d25  AIB-1.1-d25-7.8B     d50  AIB-1.1-d50-7.8B
         d100 AIB-1.1-7.8B (= AIB 1.1)    d200 AIB-1.1-d200-7.8B
다음:  BasicScript03 (병합, 같은 --scale)

사용법:
    cd /workspace/AIB/dataset/basic/processed/1.1 && unzip -o dataset.zip
    cd /workspace/AIB && mkdir -p /workspace/logs
    nohup python -u dataset/basic/scripts/BasicScript02.py --scale d100 >> /workspace/logs/basic-d100.log 2>&1 &
    nohup bash ops/watchdog.sh basic d100 >/dev/null 2>&1 &      # 예기치 않은 종료 시 자동 재개
    tail -f /workspace/logs/basic-d100.log

    규모마다 Pod을 따로 띄워 동시에 돌린다. 예상 시간(A40, 1 epoch):
    d25 약 3시간, d50 약 6시간, d100 약 11.5시간, d200 약 23시간.

    -u  : 빼면 로그가 8KB씩 묶여 늦게 찍히고, 프로세스가 죽으면 버퍼째 사라진다.
    >>  : 이어 학습할 때 이전 로그를 지우지 않는다.
    같은 명령을 다시 실행하면 마지막 체크포인트에서 이어진다.

학습 조건 (AIB 1.0(구 AIB-Core) 대비 바뀐 점에 ★)
    ★ 시스템 프롬프트: 에이브 정체성 문장 (aib/prompts.py BASIC_SYSTEM)
      이전에는 "You are EXAONE model from LG AI Research"를 6만 건 전부에 붙였다.
    ★ 손실: 어시스턴트 응답 토큰에만 (aib/training.py)
    ★ 데이터: 원문 단위 분리, 요약 원문 정상화, 판정 과제 제외 (BasicScript01)
    ★ 최종 어댑터: eval_loss 최저 체크포인트가 아니라 마지막 스텝 (aib/training.py load_best)
    그 밖의 값(LoRA, 학습률, 배치, 길이)은 이전과 같다.

epoch는 1로 고정한다 (EPOCHS). 데이터 규모 실험의 통제 변수이므로 규모마다 바꾸지 않는다.
그래서 데이터가 늘면 학습 스텝도 같은 비율로 는다 (d25 약 860스텝 ~ d200 약 6,860스텝).
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402
from aib.prompts import BASIC_SYSTEM, basic_user  # noqa: E402
from aib.training import TrainSettings, run  # noqa: E402

DATA = config.data_dir("basic")  # dataset/basic/processed/1.1/
EPOCHS = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True, choices=config.SCALES,
                    help="학습 데이터 규모 (기준량 대비 %%). d100이 AIB 1.1이다")
    args = ap.parse_args()
    percent = int(args.scale[1:])
    name = config.scale_name(args.scale)
    print(f"규모 {args.scale}: train.jsonl에서 scale ≤ {percent}인 행 / 산출물 {name}")

    run(TrainSettings(
        base_model=config.BASE_MODEL,
        system_prompt=BASIC_SYSTEM,
        build_user=basic_user,
        train_file=DATA / "train.jsonl",
        valid_file=DATA / "valid.jsonl",
        ckpt_dir=config.ckpt_dir(name),
        adapter_dir=config.adapter_dir(name),
        epochs=EPOCHS,
        select=lambda row: row["scale"] <= percent,
        learning_rate=2e-4,
        batch_size=2,
        grad_accum=8,                # 실질 배치 16
        eval_batch_size=4,
        max_seq_length=2048,
    ))
    print(f"다음 단계: BasicScript03.py --scale {args.scale} (병합)")


if __name__ == "__main__":
    main()
