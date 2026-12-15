"""에이브(AIB) 공용 모듈.

여러 스크립트가 같은 값을 따로 들고 있다가 서로 어긋나는 일을 막으려고 한곳에 모았다.
(예: 학습 때와 평가 때의 시스템 프롬프트가 달라 측정이 왜곡된 적이 있다.)

    config.py    모델 이름, 커밋, LoRA 설정, 저장 경로
    prompts.py   시스템 프롬프트와 채팅 메시지 조립 (학습·평가·배포 공통)
    modeling.py  토크나이저·모델 로드
    training.py  QLoRA 학습 (응답 토큰에만 손실)
    merging.py   LoRA 어댑터 병합

스크립트에서 쓰는 법: 리포지터리 루트를 sys.path에 넣은 뒤 `from aib import config`.
"""

import os as _os

# 허브 캐시 위치. 허깅페이스 라이브러리(transformers, datasets, peft)는 처음 import될 때
# HF_HOME을 읽고 고정하므로, 그보다 먼저 실행되는 이 파일에서 정한다. 모든 스크립트는
# `from aib import ...`를 허깅페이스 라이브러리보다 먼저 쓴다.
# Runpod에서는 볼륨(/workspace)에 둔다. 컨테이너 디스크(/root/.cache)에 두면 Pod을 재시작할
# 때마다 15.6GB 베이스를 다시 받고, 학습·병합·평가가 같은 모델을 따로 받아 디스크가 찬다.
if _os.path.isdir("/workspace"):
    _os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
_os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")   # hf_transfer 미설치 환경에서 다운로드 실패 방지
