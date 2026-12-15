"""
[BasicScript03] AIB basic(기본 모델) 어댑터 병합

실행 위치: Runpod (GPU 권장)
입력:  /workspace/AIB-1.1-7.8B-LoRA  (BasicScript02 결과)
출력:  /workspace/AIB-1.1-7.8B       AIB 1.1 기본 모델(병합 완성 모델). 플러그인은 모두 이 위에 얹는다
다음:  eval/EvalScript02.py (평가), 플러그인 학습(SecureScript04 등)

사용법:
    cd /workspace/AIB
    nohup python -u dataset/basic/scripts/BasicScript03.py >> /workspace/logs/merge.log 2>&1 &

재개 기능이 없다. 중간에 끊기면 처음부터 다시 실행한다.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402
from aib.merging import merge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=config.BASIC_NAME, help="BasicScript02의 --name과 같게")
    args = ap.parse_args()
    merge(config.BASE_MODEL, config.adapter_dir(args.name), config.merged_dir(args.name))


if __name__ == "__main__":
    main()
