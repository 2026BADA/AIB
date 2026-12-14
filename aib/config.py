"""모든 스크립트가 함께 쓰는 설정값."""

import os
from pathlib import Path

# ── 베이스 모델 ──────────────────────────────────────────────────────────────
# EXAONE은 커스텀 모델링 코드(trust_remote_code)에 의존한다. 허브의 최신 코드는
# transformers 4.43.1과 맞지 않으므로 반드시 이 커밋으로 고정해 내려받는다.
BASE_MODEL = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
BASE_REVISION = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

# ── 모델 이름 ────────────────────────────────────────────────────────────────
# 로컬 폴더 이름과 허브 저장소 이름을 똑같이 맞춘다.
#   {이름}        병합이 끝난 완성 모델
#   {이름}-LoRA   어댑터
#   {이름}-ckpt   학습 체크포인트
BASIC_NAME = "AIB-Basic-7.8B"
SECURE_NAME = "AIB-Secure-7.8B"

# ── 경로 ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
# Runpod 볼륨. Pod을 재시작해도 남는 곳이라 체크포인트·모델을 여기 둔다.
WORKSPACE = Path(os.environ.get("AIB_WORKSPACE", "/workspace"))


def merged_dir(name: str) -> Path:
    return WORKSPACE / name


def adapter_dir(name: str) -> Path:
    return WORKSPACE / f"{name}-LoRA"


def ckpt_dir(name: str) -> Path:
    return WORKSPACE / f"{name}-ckpt"


# ── LoRA (베이직·세큐어 공통) ────────────────────────────────────────────────
# EXAONE의 실제 모듈 이름이다. Llama 관례(o_proj, gate_proj ...)를 쓰면
# 오류 없이 q/k/v에만 어댑터가 붙는다. 정상이면 학습 파라미터가 41,943,040개다.
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj",
                       "c_fc_0", "c_fc_1", "c_proj"]
EXPECTED_TRAINABLE_PARAMS = 41_943_040

SEED = 42
