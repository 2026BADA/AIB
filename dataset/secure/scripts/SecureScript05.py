"""
[SecureScript05] 에이브 세큐어 어댑터 병합

실행 위치: Runpod (GPU 권장)
입력:  /workspace/AIB-Basic-7.8B        베이스 (에이브 베이직 병합 모델, 읽기만 한다)
       /workspace/AIB-Secure-7.8B-LoRA  SecureScript04 결과
출력:  /workspace/AIB-Secure-7.8B       병합 완성 모델
다음:  eval/EvalScript02.py --tasks secure, ops/upload_hf.py

사용법:
    cd /workspace/AIB
    nohup python -u dataset/secure/scripts/SecureScript05.py >> /workspace/logs/merge.log 2>&1 &

베이스가 허브가 아니라 로컬 베이직 모델이므로, 커스텀 모델링 코드도 그 폴더에서
복사한다(BasicScript03이 고정 커밋 스냅샷에서 가져다 둔 파일).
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
    ap.add_argument("--base", default=str(config.merged_dir(config.BASIC_NAME)))
    ap.add_argument("--name", default=config.SECURE_NAME)
    args = ap.parse_args()
    if not Path(args.base).is_dir():
        raise SystemExit(f"베이직 병합 모델이 없습니다: {args.base}")
    merge(args.base, config.adapter_dir(args.name), config.merged_dir(args.name))


if __name__ == "__main__":
    main()
