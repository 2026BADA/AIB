"""모든 스크립트가 함께 쓰는 설정값. 이름 규범은 README의 '모델 정보'를 따른다."""

import os
from pathlib import Path

# ── 베이스 모델 (LG AI Research) ─────────────────────────────────────────────
# EXAONE은 커스텀 모델링 코드(trust_remote_code)에 의존한다. 허브의 최신 코드는
# transformers 4.43.1과 맞지 않으므로 반드시 이 커밋으로 고정해 내려받는다.
BASE_MODEL = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
BASE_REVISION = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

# ── 에이브 이름 ──────────────────────────────────────────────────────────────
# 공식 명칭은 "AIB 1.1"이다. 코드와 폴더에서는 기본 모델을 basic, 플러그인을 secure 등
# 소문자 구분명으로 부른다. 저장소 이름은 아래 함수로만 만든다.
AIB_VERSION = "1.1"
PARAMS = "7.8B"

# 허깅페이스 저장소 소유자 ID (조직 또는 개인 계정). 주소와 코드에는 화면 이름이 아니라 이 ID를 쓴다.
# AIB 1.0 저장소는 처음에 2026BADA 조직에 올렸고, BADA-AI 조직으로 옮긴다.
# AIB 1.1은 토큰에 BADA-AI 조직의 저장소 생성 권한이 없어 개인 계정 km012489에 비공개로 올렸다.
# AIB 1.2부터는 BADA-AI 조직에 올리며, 그때 기본값을 "BADA-AI"로 바꾼다.
# 다른 위치에 올릴 때는 환경변수 AIB_HF_NAMESPACE로 덮어쓴다.
HF_NAMESPACE = os.environ.get("AIB_HF_NAMESPACE", "km012489")

# 기본 모델: AIB-1.1-7.8B (병합 완성 모델), AIB-1.1-7.8B-LoRA (학습 원본 어댑터)
BASIC_NAME = f"AIB-{AIB_VERSION}-{PARAMS}"

# 데이터 규모 실험(소논문)의 모델. d100이 곧 그 버전의 기본 모델(AIB 1.1)이다.
# 나머지는 실험 전용이라 허브에 올리지 않는다. 예: AIB-1.1-d25-7.8B
SCALES = ["d25", "d50", "d100", "d200"]


def scale_name(scale: str) -> str:
    if scale not in SCALES:
        raise ValueError(f"규모는 {SCALES} 중 하나: {scale}")
    return BASIC_NAME if scale == "d100" else f"AIB-{AIB_VERSION}-{scale}-{PARAMS}"

# 플러그인: 기본 모델 위에 얹어 켜고 끄는 LoRA 어댑터. 병합하지 않고 배포한다.
# 구분명(소문자) → 표기명. 새 플러그인은 여기와 aib/prompts.py의 PLUGIN_PROMPTS에 추가한다.
PLUGINS = {
    "secure": "Secure",
}


def plugin_name(plugin: str) -> str:
    """플러그인 이름의 줄기. 어댑터 저장소는 여기에 -LoRA가 붙는다. 예: AIB-1.1-Secure"""
    return f"AIB-{AIB_VERSION}-{PLUGINS[plugin]}"


def hub_id(name: str) -> str:
    return f"{HF_NAMESPACE}/{name}"


# ── 경로 ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
# Runpod 볼륨. Pod을 재시작해도 남는 곳이라 체크포인트·모델을 여기 둔다.
# 로컬 폴더 이름은 허브 저장소 이름과 똑같이 맞춘다.
WORKSPACE = Path(os.environ.get("AIB_WORKSPACE", "/workspace"))


# 학습 데이터 버전. 모델 버전과 따로 둔다: 데이터를 다시 만들지 않은 모델은 이전 버전
# 데이터를 그대로 쓴다. (secure는 1.0 데이터 그대로, 처리 방식이 바뀐 basic만 1.1)
# 데이터 처리 방식을 바꾸면 먼저 여기 버전을 올린 뒤 데이터 스크립트를 실행한다.
# 그래야 이전 버전 폴더를 덮어쓰지 않는다 (SecureScript02는 출력 폴더를 지우고 다시 만든다).
DATA_VERSION = {"basic": "1.1", "secure": "1.0"}


def data_dir(model: str) -> Path:
    """학습 데이터 폴더. 예: dataset/basic/processed/1.1/

    이전 버전 폴더는 그대로 남겨 둔다 (결함이 있던 데이터는 'x.y (invalid)'로 표시).
    """
    return REPO_ROOT / "dataset" / model / "processed" / DATA_VERSION[model]


def merged_dir(name: str) -> Path:
    return WORKSPACE / name


def adapter_dir(name: str) -> Path:
    return WORKSPACE / f"{name}-LoRA"


def ckpt_dir(name: str) -> Path:
    return WORKSPACE / f"{name}-ckpt"


# ── LoRA (기본 모델·플러그인 공통) ────────────────────────────────────────────────
# EXAONE의 실제 모듈 이름이다. Llama 관례(o_proj, gate_proj ...)를 쓰면
# 오류 없이 q/k/v에만 어댑터가 붙는다. 정상이면 학습 파라미터가 41,943,040개다.
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj",
                       "c_fc_0", "c_fc_1", "c_proj"]
EXPECTED_TRAINABLE_PARAMS = 41_943_040

SEED = 42
