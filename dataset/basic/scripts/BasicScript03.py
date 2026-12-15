"""
[BasicScript03] AIB basic(기본 모델) 어댑터 병합

실행 위치: Runpod (GPU 권장)
입력:  /workspace/{모델명}-LoRA  (BasicScript02 결과)
출력:  /workspace/{모델명}       병합 완성 모델. d100(AIB-1.1-7.8B)이 AIB 1.1 기본 모델이며
                                 플러그인은 모두 이 위에 얹는다
다음:  eval/EvalScript02.py (평가), 플러그인 학습(SecureScript04 등)

사용법 (보통은 ops/pipeline.sh가 학습 직후 실행한다):
    cd /workspace/AIB
    nohup python -u dataset/basic/scripts/BasicScript03.py --scale d100 >> /workspace/logs/merge-d100.log 2>&1 &

재개 기능이 없다. 중간에 끊기면 처음부터 다시 실행한다.
병합 폴더는 쓰는 도중에도 보이므로, 폴더가 있다고 병합이 끝난 것은 아니다.
pipeline.sh는 이 스크립트가 정상 종료한 뒤에 다음 단계로 넘어간다.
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
    ap.add_argument("--scale", required=True, choices=config.SCALES, help="BasicScript02의 --scale과 같게")
    args = ap.parse_args()
    name = config.scale_name(args.scale)
    merge(config.BASE_MODEL, config.adapter_dir(name), config.merged_dir(name))


if __name__ == "__main__":
    main()