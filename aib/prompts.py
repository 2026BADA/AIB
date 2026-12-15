"""시스템 프롬프트와 채팅 메시지 조립.

학습(BasicScript02, SecureScript04), 평가(EvalScript02), 배포(ops/app.py)가
모두 이 파일을 쓴다. 모델은 학습한 형식으로 물었을 때 학습한 대로 답하므로,
프롬프트를 고칠 때는 여기서만 고친다.

이 파일은 torch 등 무거운 라이브러리를 import하지 않는다(HF Space에서도 쓴다).
"""

# 기본 모델(AIB basic)의 시스템 프롬프트. 학습 데이터 전체에 붙는다.
BASIC_SYSTEM = (
    "당신은 에이브(AIB)입니다. 북일고등학교 프로그래밍 동아리 BADA의 인공지능 부서가 "
    "LG AI Research의 EXAONE-3.5-7.8B-Instruct를 기반으로 파인 튜닝한 인공지능 모델입니다."
)

# AIB 1.0(구 AIB-Core, 2026-08 학습)이 실제로 학습한 시스템 프롬프트.
# 새 학습에는 쓰지 않는다. 기존 모델을 학습 조건 그대로 평가할 때만 쓴다.
LEGACY_SYSTEM = "You are EXAONE model from LG AI Research, a helpful assistant."

# Secure 플러그인의 시스템 프롬프트와 지시문.
SECURE_SYSTEM = "당신은 한국어 문자 메시지 보안 분석 도우미입니다."
SECURE_INSTRUCTION = "다음 문자 메시지가 스미싱인지 판단하고, 위험도와 대응 방법을 쉽게 설명하세요."

# 평가에서 --system 으로 고르는 이름
SYSTEM_PROMPTS = {
    "aib": BASIC_SYSTEM,
    "legacy": LEGACY_SYSTEM,
    "none": None,
}


def basic_user(sample: dict) -> str:
    """기본 모델 데이터 한 건의 사용자 발화: 지시문 + (있으면) 자료."""
    text = sample["instruction"]
    if sample.get("input", "").strip():
        text += "\n\n" + sample["input"]
    return text


def secure_user(sample: dict) -> str:
    """Secure 플러그인 데이터 한 건의 사용자 발화."""
    return f"{sample['instruction']}\n\n문자 메시지:\n{sample['input']}"


# 플러그인별 프롬프트. 키는 aib/config.py의 PLUGINS와 같다.
#   system      학습 때 쓴 시스템 프롬프트
#   build_user  데이터 한 건 → 사용자 발화 (학습·평가용)
#   instruction 배포 화면에서 사용자 입력 앞에 붙이는 지시문
PLUGIN_PROMPTS = {
    "secure": {
        "system": SECURE_SYSTEM,
        "build_user": secure_user,
        "instruction": SECURE_INSTRUCTION,
    },
}


def build_messages(system, user: str, answer: str = None) -> list:
    """채팅 템플릿에 넣을 메시지 목록. system이 None이면 시스템 발화를 넣지 않는다."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages
