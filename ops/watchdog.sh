#!/bin/bash
# 학습 프로세스를 감시하다가 예기치 않게 종료되면 마지막 체크포인트에서 재개한다.
# 동시에 메모리·GPU 사용량을 주기적으로 표본 기록하여 사인 규명 자료를 남긴다.
#
# 사용법:
#   cd /workspace/AIB
#   nohup bash ops/watchdog.sh security >/dev/null 2>&1 &
#
# 남기는 기록 (둘 다 /workspace/logs/ops/)
#   watchdog.log  이벤트 -- 감시 시작, 사망 감지, 재개 시도, 정상 완료
#   crash.log     표본 -- 60초 간격 RSS·시스템 메모리·GPU, 그리고 사망 표시선
#
#   두 파일을 나누는 이유는 데이터 형태가 다르기 때문이다. 13시간 학습이면
#   표본이 700줄 넘게 쌓이는데, 여기에 이벤트 몇 줄을 섞으면 파묻힌다.
#   사인을 볼 때는 crash.log에서 사망 표시선 직전 표본들을 거슬러 읽는다.
#
# 배경: 2026-08-10 코어 학습에서 traceback 없이 프로세스가 두 번 사라졌다
#   (cgroup OOM 아님, 디스크 부족 아님, 원인 미특정). 코드로 막을 수 있는
#   종류가 아니어서 자동 재개로 유휴 GPU 과금을 막는 쪽으로 대응한다.
#   실제로 첫 사망은 3시간 29분(약 $1.6)을 그냥 태웠다.
#
# 전제: CORES04/SECUS04에 torch.load 호환 처리가 있어야 재개가 성립한다
#   (README 섹션 2-(1) 참조). 없으면 재개 시도가 전부 실패한다.
set -u

STAGE="${1:-}"
case "$STAGE" in
    core)
        SCRIPT="dataset/core/scripts/CORES04.py"
        DONE_FILE="/workspace/AIB-Core-7.8B-LoRA/adapter_model.safetensors"
        LOG="/workspace/logs/core.log"
        ;;
    security)
        SCRIPT="dataset/security/scripts/SECUS04.py"
        DONE_FILE="/workspace/AIB-Security-7.8B-LoRA/adapter_model.safetensors"
        LOG="/workspace/logs/security.log"
        ;;
    *)
        echo "사용법: bash ops/watchdog.sh {core|security}" >&2
        exit 2
        ;;
esac

# 같은 오류로 무한 재시도하며 GPU 비용을 태우지 않도록 상한을 둔다.
MAX_RETRIES="${MAX_RETRIES:-10}"
POLL_SEC=60
BACKOFF_SEC=300
OPS_DIR="/workspace/logs/ops"
EVENT_LOG="$OPS_DIR/watchdog.log"
CRASH_LOG="$OPS_DIR/crash.log"

cd /workspace/AIB || exit 1
mkdir -p "$OPS_DIR"
export HF_HUB_ENABLE_HF_TRANSFER=0

note() { echo "$(date -u '+%F %T') [$STAGE] $*" >> "$EVENT_LOG"; }

sample() {
    local pid rss_kb
    pid="$(pgrep -f "$SCRIPT" | head -1)"
    rss_kb="$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')"
    printf '%s pid=%s rss=%sMB sys=%s gpu=%s\n' \
        "$(date -u '+%F %T')" "${pid:-none}" "$(( ${rss_kb:-0} / 1024 ))" \
        "$(free -m | awk '/^Mem:/{print $3"/"$2"MB"}')" \
        "$(nvidia-smi --query-gpu=memory.used,utilization.gpu \
             --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ')" \
        >> "$CRASH_LOG"
}

note "감시 시작 (대상 $SCRIPT, 최대 재개 ${MAX_RETRIES}회)"

tries=0
while true; do
    if pgrep -f "$SCRIPT" >/dev/null; then
        sample
        sleep "$POLL_SEC"
        continue
    fi
    # 프로세스가 없다 -- 정상 완료인지 사망인지는 산출물 유무로 판정한다.
    if [ -f "$DONE_FILE" ]; then
        note "학습 정상 완료. 감시 종료"
        echo "$(date -u '+%F %T') ===== 정상 완료 =====" >> "$CRASH_LOG"
        exit 0
    fi
    tries=$((tries + 1))
    echo "$(date -u '+%F %T') ===== 사망 감지 (재개 시도 #${tries}) =====" >> "$CRASH_LOG"
    if [ "$tries" -gt "$MAX_RETRIES" ]; then
        note "재개 ${MAX_RETRIES}회 소진. 사람 확인 필요"
        exit 1
    fi
    note "프로세스 사망 감지 -> 재개 시도 #${tries}"
    nohup python -u "$SCRIPT" >> "$LOG" 2>&1 &
    sleep "$BACKOFF_SEC"
done
