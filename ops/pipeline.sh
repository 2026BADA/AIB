#!/bin/bash
# 한 Pod의 학습 → 병합 → 평가 → 백업 → 정지를 사람 손 없이 이어 실행한다.
#
# 사용법 (Pod마다 하나만 띄운다):
#   cd /workspace/AIB
#   read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo
#   nohup bash ops/pipeline.sh d200 --finish                        >> /workspace/logs/pipeline.log 2>&1 &
#   nohup bash ops/pipeline.sh d100 --secure --finish               >> /workspace/logs/pipeline.log 2>&1 &
#   nohup bash ops/pipeline.sh d25 d50 --exaone --rehearsal --finish >> /workspace/logs/pipeline.log 2>&1 &
#   tail -f /workspace/logs/pipeline.log
#
# 하는 일
#   0. 학습 데이터 압축 해제, 학습 전 점검 (ops/check.py, 수 분. --rehearsal이면 리허설 20~30분)
#   1. 학습 (BasicScript02). 프로세스가 죽으면 마지막 체크포인트에서 자동 재개 (최대 5회)
#   2. 병합 (BasicScript03) → 3. 평가 (EvalScript02, 결과는 results/1.2/exp)
#   규모를 둘 이상 주면 앞 규모의 학습이 끝나는 즉시 다음 규모 학습을 시작하고,
#   그동안 앞 규모를 병합·평가한다.
#
# 선택
#   --exaone     시작과 함께 베이스 EXAONE(데이터 0%)을 같은 GPU에서 평가한다
#   --secure     d100 병합 직후 Secure 플러그인 학습(SecureScript04)을 시작하고,
#                끝나면 Secure 평가와 모델 업로드(ops/hub.py models)까지 한다
#   --rehearsal  학습 전 점검을 리허설(ops/check.py --full)로 한다. 실패하면 멈춘다
#   --finish     모든 작업이 끝나면 결과와 로그를 허브에 백업하고(ops/hub.py results)
#                Pod을 정지(Stop)한다. 정지하면 GPU 요금은 멈추고 볼륨 요금만 남는다.
#                백업이나 모델 업로드가 실패하면 정지하지 않는다.
#
# 같은 명령을 다시 실행하면 끝난 단계(어댑터, 병합, 평가한 과제)는 건너뛴다.
# Pod이 재시작되었다면 pip 설치와 토큰 입력부터 다시 한 뒤 같은 명령을 실행한다.
#
# 남기는 기록 (/workspace/logs)
#   pipeline.log        이 스크립트의 진행 기록 (단계 시작·완료·실패)
#   basic-{규모}.log     학습 원본. merge-{규모}.log, eval-{규모}.log, secure.log 등도 같은 자리
#   timeline.log        위 원본에서 loss·eval_loss·재개·오류 줄만 뽑은 요약 (끝날 때 생성)
#   env-{호스트}.txt     GPU 이름, 드라이버, 파이썬·패키지 버전 (소논문 실험 환경 기록)
#   ops/watchdog.log    학습 감시 이벤트 (시작, 사망 감지, 재개, 완료)
#   ops/crash.log       60초 간격 메모리·GPU 표본과 사망 표시선
#     배경: AIB 1.0 학습에서 traceback 없이 프로세스가 두 번 사라졌다 (OOM·디스크 부족 아님,
#     원인 미특정). 막을 수 없는 종류라 자동 재개로 유휴 GPU 요금을 막고, 사인 규명용 표본을 남긴다.
set -u
cd /workspace/AIB || exit 1
LOGS=/workspace/logs
OPS=$LOGS/ops
DONE=/workspace/.done             # 끝난 단계 표시 (병합처럼 산출물만으로 완료를 알 수 없는 단계)
mkdir -p "$OPS" "$DONE"
POLL=${PIPELINE_POLL:-60}         # 감시 간격(초)
SETTLE=${PIPELINE_SETTLE:-30}     # 프로세스를 띄운 뒤 다시 확인하기까지 대기(초)
MAX_RESTARTS=${PIPELINE_RESTARTS:-5}

# ── 인자 ────────────────────────────────────────────────────────────────────
SCALES=(); SECURE=0; FINISH=0; EXAONE=0; REHEARSAL=0
for a in "$@"; do
    case "$a" in
        d25|d50|d100|d200) SCALES+=("$a") ;;
        --secure) SECURE=1 ;;
        --finish) FINISH=1 ;;
        --exaone) EXAONE=1 ;;
        --rehearsal) REHEARSAL=1 ;;
        *) echo "알 수 없는 인자: $a" >&2; exit 2 ;;
    esac
done
[ ${#SCALES[@]} -gt 0 ] || { echo "규모(d25 d50 d100 d200)를 하나 이상 지정합니다." >&2; exit 2; }
if { [ "$FINISH" = 1 ] || [ "$SECURE" = 1 ]; } && [ -z "${HF_TOKEN:-}" ]; then
    # 토큰 없이 시작하면 끝난 뒤 백업·업로드를 못 하고 Pod도 정지하지 않아 요금이 계속 나간다.
    echo "--finish, --secure에는 HF_TOKEN이 필요합니다:" >&2
    echo '  read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo' >&2
    exit 2
fi

log() { echo "$(date '+%F %T') [pipeline] $*"; }
cfg() { python -c "from aib import config; print($1)"; }
VER=$(cfg config.AIB_VERSION)
# 프로세스 찾기 패턴은 명령줄 맨 앞부터 맞춘다. 앞을 고정하지 않으면 같은 문자열이 든
# 다른 셸(예: sh -c '... BasicScript02.py ...')까지 잡힌다.
PY='^[^ ]*python[0-9.]* -u '

# ── 학습 감시 (프로세스가 죽으면 다시 띄운다) ─────────────────────────────────────
sample() {   # 메모리·GPU 표본 한 줄
    local pid rss
    pid=$(pgrep -f "$2" | head -1)
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
    printf '%s [%s] pid=%s rss=%sMB sys=%s gpu=%s\n' "$(date '+%F %T')" "$1" "${pid:-none}" \
        "$(( ${rss:-0} / 1024 ))" "$(free -m | awk '/^Mem:/{print $3"/"$2"MB"}')" \
        "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ')" \
        >> "$OPS/crash.log"
}

# 학습 명령을 띄우고 끝날 때까지 지킨다. 완료 파일이 생기면 0, 재시작을 다 쓰면 1을 돌려준다.
# 이미 돌고 있는 같은 학습(예: 이 스크립트를 다시 실행한 경우)이 있으면 새로 띄우지 않고 지켜본다.
supervise() {   # $1 이름, $2 완료 파일, $3 로그, $4 학습 스크립트, 나머지: 스크립트 인자
    local name=$1 done_file=$2 log_file=$3; shift 3
    local cmd="$*" pattern starts=0
    pattern="${PY}${cmd//./\\.}( |\$)"
    echo "$(date '+%F %T') [$name] 감시 시작" >> "$OPS/watchdog.log"
    while true; do
        if pgrep -f "$pattern" >/dev/null; then
            sample "$name" "$pattern"; sleep "$POLL"; continue
        fi
        if [ -f "$done_file" ]; then
            echo "$(date '+%F %T') [$name] 학습 완료" >> "$OPS/watchdog.log"
            return 0
        fi
        if [ "$starts" -gt 0 ]; then
            echo "$(date '+%F %T') [$name] ===== 사망 감지 =====" >> "$OPS/crash.log"
            echo "$(date '+%F %T') [$name] 프로세스 사망 감지" >> "$OPS/watchdog.log"
        fi
        if [ "$starts" -gt "$MAX_RESTARTS" ]; then
            echo "$(date '+%F %T') [$name] 재시작 ${MAX_RESTARTS}회 소진. 사람 확인 필요" >> "$OPS/watchdog.log"
            return 1
        fi
        [ "$starts" -gt 0 ] && echo "$(date '+%F %T') [$name] 재개 시도 #$starts" >> "$OPS/watchdog.log"
        [ "$starts" -gt 0 ] && echo "===== $(date '+%F %T') 재개 #$starts =====" >> "$log_file"
        nohup python -u "$@" >> "$log_file" 2>&1 &
        starts=$((starts + 1))
        sleep "$SETTLE"
    done
}

# ── 기본 모델 ────────────────────────────────────────────────────────────────
declare -A TRAIN_PID
adapter_done() { echo "/workspace/$1-LoRA/adapter_model.safetensors"; }

start_train() {   # $1 규모
    local s=$1 name
    name=$(cfg "config.scale_name('$s')")
    [ -f "$(adapter_done "$name")" ] && { log "$s 학습: 이미 완료"; return 0; }
    log "$s 학습 시작 → $LOGS/basic-$s.log"
    supervise "basic-$s" "$(adapter_done "$name")" "$LOGS/basic-$s.log" \
        dataset/basic/scripts/BasicScript02.py --scale "$s" &
    TRAIN_PID[$s]=$!
}

wait_train() {   # $1 규모
    local s=$1 name
    name=$(cfg "config.scale_name('$s')")
    [ -n "${TRAIN_PID[$s]:-}" ] && wait "${TRAIN_PID[$s]}"
    [ -f "$(adapter_done "$name")" ]
}

merge_scale() {   # $1 규모. 병합 폴더는 쓰는 도중에도 보이므로, 끝난 뒤 표시 파일로 완료를 알린다.
    local s=$1
    [ -f "$DONE/merge-$s" ] && return 0
    log "$s 병합 → $LOGS/merge-$s.log"
    python -u dataset/basic/scripts/BasicScript03.py --scale "$s" >> "$LOGS/merge-$s.log" 2>&1 || return 1
    touch "$DONE/merge-$s"
}

evaluate() {   # $1 로그 이름, 나머지: EvalScript02 인자. 끊기면 끝난 과제를 건너뛰고 한 번 더 한다.
    local name=$1 try; shift
    for try in 1 2; do
        log "$name 평가 (시도 $try) → $LOGS/eval-$name.log"
        python -u eval/EvalScript02.py "$@" >> "$LOGS/eval-$name.log" 2>&1 && return 0
    done
    return 1
}

eval_scale() {   # $1 규모
    local s=$1 name extra=()
    name=$(cfg "config.scale_name('$s')")
    [ "$s" = d100 ] && extra=(--also "results/$VER")       # d100 = AIB 1.1이라 버전 폴더에도 쓴다
    evaluate "$s" --out results/1.2/exp --model "/workspace/$name" --alias "AIB-$VER-$s" "${extra[@]}"
}

# ── Secure 플러그인 ──────────────────────────────────────────────────────────
PLUG=$(cfg "config.plugin_name('secure')")
SECURE_PID=""
start_secure() {
    [ -f "$(adapter_done "$PLUG")" ] && { log "Secure 학습: 이미 완료"; return 0; }
    log "Secure 학습 시작 → $LOGS/secure.log"
    supervise secure "$(adapter_done "$PLUG")" "$LOGS/secure.log" dataset/secure/scripts/SecureScript04.py &
    SECURE_PID=$!
}

finish_secure() {   # 실패 1, 업로드 실패 2
    [ -n "$SECURE_PID" ] && wait "$SECURE_PID"
    [ -f "$(adapter_done "$PLUG")" ] || { log "Secure 학습 실패: $LOGS/secure.log, $OPS/watchdog.log 확인"; return 1; }
    evaluate secure --out "results/$VER" --tasks secure --model "/workspace/$(cfg config.BASIC_NAME)" \
        --plugin "/workspace/$PLUG-LoRA" --alias "AIB-$VER+Secure" || { log "Secure 평가 실패"; return 1; }
    if [ ! -f "$DONE/upload" ]; then
        log "모델 업로드 → $LOGS/upload.log"
        python -u ops/hub.py models >> "$LOGS/upload.log" 2>&1 || { log "업로드 실패"; return 2; }
        touch "$DONE/upload"
    fi
}

# ── 마무리 ───────────────────────────────────────────────────────────────────
make_timeline() {   # 학습·병합·평가 원본에서 핵심 줄만 뽑는다 (tqdm의 \r을 줄바꿈으로 편다)
    (cd "$LOGS" && cat basic-*.log merge-*.log secure.log eval-*.log 2>/dev/null | tr '\r' '\n' \
        | grep -aE "^=====|trainable params|'loss'|eval_loss|재개|학습 시작|완료|저장:|Traceback|Error" \
        > timeline.log) || true
}

finish() {   # $1 ok|fail, $2 stop|nostop
    local code=0; [ "$1" = ok ] || code=1
    log "다른 GPU 작업이 끝나기를 기다림"
    wait                                                    # 이 스크립트가 띄운 작업
    while pgrep -f "$PY(dataset|eval)/" >/dev/null; do sleep "$POLL"; done   # 이전 실행이 남긴 작업
    make_timeline
    [ "$FINISH" = 1 ] || { log "끝 ($1)"; exit $code; }
    if ! python -u ops/hub.py results >> "$LOGS/upload.log" 2>&1; then
        log "백업 실패 ($LOGS/upload.log). Pod을 정지하지 않음"
    elif [ "$2" = nostop ]; then
        log "백업 완료. 모델 업로드를 다시 해야 하므로 Pod은 정지하지 않음 (python ops/hub.py models)"
    else
        log "백업 완료. Pod 정지"
        runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID"
    fi
    exit $code
}

# ── 실행 ────────────────────────────────────────────────────────────────────
log "시작: 규모 ${SCALES[*]} / exaone=$EXAONE / secure=$SECURE / rehearsal=$REHEARSAL / finish=$FINISH"
{ date; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; python -V; pip freeze; } \
    > "$LOGS/env-$(hostname).txt" 2>&1

check=(ops/check.py); mark="$DONE/check"
[ "$REHEARSAL" = 1 ] && { check+=(--full); mark="$DONE/check-full"; }
if [ -f "$mark" ]; then
    log "학습 전 점검: 이미 통과"
else
    log "학습 전 점검 → $OPS/check.log"
    python -u "${check[@]}" >> "$OPS/check.log" 2>&1 || { log "점검 실패: $OPS/check.log 확인"; finish fail stop; }
    touch "$mark"
fi

start_train "${SCALES[0]}"
if [ "$EXAONE" = 1 ]; then
    evaluate exaone --out results/1.2/exp --model "$(cfg config.BASE_MODEL)" --alias EXAONE-3.5-7.8B &
    EXAONE_PID=$!
fi
for i in "${!SCALES[@]}"; do
    s=${SCALES[$i]}
    wait_train "$s" || { log "$s 학습 실패: $LOGS/basic-$s.log, $OPS/watchdog.log 확인"; finish fail stop; }
    log "$s 학습 완료"
    next=${SCALES[$((i + 1))]:-}
    [ -n "$next" ] && start_train "$next"
    merge_scale "$s" || { log "$s 병합 실패: $LOGS/merge-$s.log 확인"; finish fail stop; }
    [ "$SECURE" = 1 ] && [ "$s" = d100 ] && start_secure
    eval_scale "$s" || { log "$s 평가 실패: $LOGS/eval-$s.log 확인"; finish fail stop; }
    log "$s 평가 완료"
done

if [ "$SECURE" = 1 ]; then
    finish_secure; rc=$?
    [ "$rc" = 1 ] && finish fail stop
    [ "$rc" = 2 ] && finish fail nostop
fi
if [ "$EXAONE" = 1 ]; then
    wait "$EXAONE_PID" || { log "EXAONE 평가 실패: $LOGS/eval-exaone.log 확인"; finish fail stop; }
fi
log "모든 단계 완료"
finish ok stop
