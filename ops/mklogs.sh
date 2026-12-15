#!/bin/bash
# 통합 로그(pipeline.log)와 읽기용 요약(timeline.log)을 단계별 원본에서 재생성한다.
#
# 사용법:
#   cd /workspace/AIB && bash ops/mklogs.sh
#
# 단계가 하나 끝날 때마다 실행하면 두 파일이 최신 상태로 갱신된다.
# 원본은 건드리지 않으므로 몇 번을 돌려도 안전하다.
#
# /workspace/logs 규약
#   basic-{규모}.log  기본 모델 학습 원본 (예: basic-d100.log. 중단·재개 경계는 ===== 구분선)
#   merge-{규모}.log  병합 원본
#   secure.log    Secure 플러그인 학습 원본
#   pipeline.log  위 셋을 단계 순으로 이어붙인 통합 원본   <- 이 스크립트가 생성
#   timeline.log  핵심 이벤트만 뽑은 읽기용 요약           <- 이 스크립트가 생성
#   ops/          운영 기록 (학습 기록과 분리)
#     watchdog.log  감시 이벤트 (사망 감지·재개·완료)
#     crash.log     자원 표본 (60초 간격 RSS·메모리·GPU) + 사망 표시선
#     smoke.log     학습 전 4bit 로드 검증 결과
set -eu

LOGDIR="${LOGDIR:-/workspace/logs}"
cd "$LOGDIR"

{
    for f in basic-*.log merge-*.log secure.log; do
        [ -f "$f" ] || continue
        printf '\n########## %s (최종수정 %s) ##########\n\n' \
               "$f" "$(stat -c %y "$f" | cut -d. -f1)"
        cat "$f"
    done
} > pipeline.log

# tqdm 진행바는 \r로 같은 줄을 덮어쓰기 때문에, 줄바꿈으로 펴지 않으면
# grep이 수천 번의 갱신을 한 줄로 취급해 아무것도 잡지 못한다.
tr '\r' '\n' < pipeline.log \
    | grep -aE "^#####|^=====|trainable params|train:|'loss'|eval_loss|재개|학습 시작|^완료|복사됨|Traceback|Error" \
    > timeline.log || true

wc -l pipeline.log timeline.log
