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
