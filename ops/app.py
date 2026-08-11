"""
에이브 채팅 인터페이스 (README 섹션 9-(4) Step 5)

브라우저에서 대화하는 웹 UI다. 코드를 모르는 사람도 링크만 열면 쓸 수 있다.
같은 파일이 두 곳에서 그대로 동작한다.

    Runpod Pod    실행하면 Gradio가 72시간짜리 공개 URL을 발급한다(share=True).
                  Space 설정 없이 즉시 확인·공유할 수 있다.
    HF Space      app.py로 올리면 그대로 뜬다. SPACE_ID 환경변수를 보고
                  share를 자동으로 끈다.

사용법 (Pod):
    pip install -q --break-system-packages gradio "transformers==4.43.1" \
        "tokenizers<0.20" "peft==0.12.0" "accelerate==0.33.0" \
        "bitsandbytes>=0.50.0" huggingface_hub
    cd /workspace/AIB
    read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo
    python ops/app.py

    # 원본 정밀도로 보고 싶을 때 (모델당 15.6GB, 40GB급 GPU 필요)
    AIB_DTYPE=bf16 python ops/app.py

HF Space로 옮길 때:
    1. huggingface.co/new-space -> SDK: Gradio, Hardware: GPU (T4 이상)
    2. 이 파일을 app.py로, ops/space_requirements.txt를 requirements.txt로 올린다
    3. Space Settings -> Variables and secrets -> Secret에 HF_TOKEN 추가
       (모델이 private이라 Space가 읽을 권한이 필요하다)

주의:
    프롬프트 형식을 학습 때와 똑같이 맞춘다. 모델은 학습한 형식으로 물었을 때만
    학습한 형식으로 답한다. 아래 PROFILES의 system과 build_user()는
    CORES04.build_text / SECUS04.build_text를 그대로 옮긴 것이므로, 학습
    스크립트를 고치면 여기도 함께 고쳐야 한다.
"""

import os
import threading

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

HF_USER = os.environ.get("HF_USER", "km012489")
HF_TOKEN = os.environ.get("HF_TOKEN")
# 기본 4bit. 모델당 약 5GB라 둘 다 올려도 11GB로 T4(16GB)에 들어간다.
# bf16은 모델당 15.6GB이므로 둘 다 쓰려면 40GB급 GPU가 필요하다.
DTYPE = os.environ.get("AIB_DTYPE", "4bit")

SECURITY_INSTRUCTION = "다음 문자 메시지가 스미싱인지 판단하고, 위험도와 대응 방법을 쉽게 설명하세요."

# 베이스가 EXAONE이라 그대로 두면 "저는 EXAONE입니다"라고 자기소개한다.
# 베이스를 밝히면서 에이브로 답하게 한다 -- EXAONE 라이선스가 파생 모델에
# 원본 표기를 요구할 수 있어, 기반을 숨기지 않는 편이 안전하다(섹션 11-(2)).
#   서술문이 아니라 항목형으로 적는다. 7.8B는 문장을 그대로 옮기지 못하고 자기
#   말로 바꾸면서 왜곡한다. 특히 코어는 요약·바꿔쓰기를 6만 건 학습해서
#   "자기소개해줘"를 "이 텍스트를 요약해줘"처럼 처리한다. 실제로 서술문으로
#   적었을 때 개발 주체가 LG로 뒤바뀌고 '북일고등학교'를 'Northill High School'로
#   지어냈다. 항목형 사실 나열 + 금지 사항 명시가 이 왜곡을 크게 줄인다.
IDENTITY = (
    "당신의 이름은 '에이브(AIB)'입니다.\n"
    "- AIB는 'Artificial Intelligence of BADA'의 약자입니다.\n"
    "- 개발: 북일고등학교 프로그래밍 동아리 BADA의 인공지능 부서\n"
    "- 기반 모델: LG AI Research의 EXAONE-3.5-7.8B-Instruct\n"
    "\n"
    "정체나 이름을 물으면 위 사실만 사용해 답하고, 아래를 지키십시오.\n"
    "- 'AIB'를 다른 말로 풀지 마십시오.\n"
    "- '북일고등학교'를 영어로 번역하지 마십시오.\n"
    "- LG AI Research가 에이브를 개발했다고 말하지 마십시오. "
    "LG AI Research는 기반 모델만 제공했습니다."
)
USE_IDENTITY = os.environ.get("AIB_IDENTITY", "1") != "0"

PROFILES = {
    "core": {
        "label": "에이브 코어 — 요약·질의응답·조건 판정",
        "repo": f"{HF_USER}/AIB-Core-7.8B",
        "system": "You are EXAONE model from LG AI Research, a helpful assistant.",
        # 코어는 이어지는 대화를 학습에 쓰지 않았으나, 베이스가 대화 모델이라
        # 맥락을 유지해도 무리가 없다.
        "multi_turn": True,
        "placeholder": "자료를 붙여넣고 요약·질문·조건 판정을 요청해 보세요.",
    },
    "security": {
        "label": "에이브 세큐리티 — 스미싱 문자 판정",
        "repo": f"{HF_USER}/AIB-Security-7.8B",
        "system": "당신은 한국어 문자 메시지 보안 분석 도우미입니다.",
        # 문자 한 건마다 독립적으로 판정하도록 학습했다. 이전 대화를 넣으면
        # 앞 문자의 판정에 끌려가므로 매번 새로 판단하게 한다.
        "multi_turn": False,
        "placeholder": "받은 문자를 그대로 붙여넣으세요. 지시문은 자동으로 붙습니다.",
    },
}
LABEL_TO_KEY = {p["label"]: k for k, p in PROFILES.items()}

_loaded = {}          # key -> (model, tokenizer). 처음 고른 모델만 올린다.
_load_lock = threading.Lock()


def get_model(key: str):
    """처음 선택될 때만 로드하고 이후에는 재사용한다."""
    with _load_lock:
        if key in _loaded:
            return _loaded[key]

        repo = PROFILES[key]["repo"]
        kwargs = {"trust_remote_code": True, "device_map": "auto", "token": HF_TOKEN}
        if DTYPE == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16

        print(f"[로드] {repo} ({DTYPE})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            repo, trust_remote_code=True, token=HF_TOKEN
        )
        model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
        model.eval()
        _loaded[key] = (model, tokenizer)
        return _loaded[key]


def build_user(key: str, message: str) -> str:
    """학습 때와 동일하게 사용자 메시지를 조립한다.

    세큐리티는 사용자가 문자 본문만 붙여넣으면 되도록 지시문을 여기서 붙인다.
    학습 데이터가 "{지시문}\n\n문자 메시지:\n{본문}" 형태였다.
    """
    if key == "security":
        return f"{SECURITY_INSTRUCTION}\n\n문자 메시지:\n{message}"
    return message


def system_prompt(profile: dict) -> str:
    """학습에 쓴 시스템 프롬프트에 정체성 안내를 덧붙인다.

    교체하지 않고 덧붙이는 이유: 코어는 이 문장 그대로 6만 건을 학습했다.
    통째로 바꾸면 학습으로 익힌 출력 형식(요약 스타일, 조건별 판정 구조)이
    약해질 수 있다. 앞부분을 보존하면 학습된 동작을 유지하면서 이름만 바뀐다.

    AIB_IDENTITY=0 으로 끄면 학습 때와 완전히 같은 프롬프트가 된다.
    정체성 안내가 판정 형식을 흐트러뜨리는지 비교할 때 쓴다.
    """
    if not USE_IDENTITY:
        return profile["system"]
    return profile["system"] + "\n\n" + IDENTITY


def normalize_history(history) -> list:
    """Gradio 버전마다 다른 대화 기록 형식을 하나로 맞춘다.

    4.x는 [[사용자, 모델], ...] 튜플, 5.x 이후는 [{"role":..., "content":...}]
    딕셔너리로 넘긴다. 6.x에서는 ChatInterface의 type 인자 자체가 제거되어
    형식을 지정할 수도 없다. 그래서 지정하지 않고 받은 것을 보고 판단한다.
    """
    messages = []
    for turn in history or []:
        if isinstance(turn, dict):
            if turn.get("role") in ("user", "assistant"):
                messages.append({"role": turn["role"],
                                 "content": str(turn.get("content", ""))})
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            user_msg, bot_msg = turn
            if user_msg:
                messages.append({"role": "user", "content": str(user_msg)})
            if bot_msg:
                messages.append({"role": "assistant", "content": str(bot_msg)})
    return messages


def respond(message, history, model_label, max_new_tokens, temperature):
    key = LABEL_TO_KEY[model_label]
    profile = PROFILES[key]

    if not message.strip():
        yield "내용을 입력해 주세요."
        return

    try:
        model, tokenizer = get_model(key)
    except Exception as exc:                      # 로드 실패를 UI에 그대로 보여준다
        yield (f"모델을 불러오지 못했습니다: {exc}\n\n"
               "HF_TOKEN이 설정되어 있고 저장소 접근 권한이 있는지 확인하세요.")
        return

    messages = [{"role": "system", "content": system_prompt(profile)}]
    if profile["multi_turn"]:
        messages += normalize_history(history)
    messages.append({"role": "user", "content": build_user(key, message)})

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=int(max_new_tokens),
        repetition_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)       # 0이면 매번 같은 답(판정 확인용)

    threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True).start()

    answer = ""
    for token in streamer:
        answer += token
        yield answer


EXAMPLES = [
    ["[Web발신] 택배 주소지가 불분명하여 배송이 보류되었습니다. 확인 http://exmp-le.kr/a1"],
    ["엄마 나 폰 액정 깨져서 수리 맡겼어. 지금 컴퓨터로 문자 보내는 중이야"],
    ["내일 3시 회의 장소가 2층 회의실로 변경되었습니다."],
]


def build_chat_interface(fn, additional_inputs):
    """Gradio 버전 차이를 흡수하며 ChatInterface를 만든다.

    examples는 additional_inputs와 함께 쓸 때 버전마다 요구하는 형태가 달라
    실패할 수 있다. 예시는 편의 기능일 뿐이므로, 문제가 생기면 예시만 빼고
    채팅 기능은 살린다.
    """
    try:
        return gr.ChatInterface(fn=fn, additional_inputs=additional_inputs,
                                examples=EXAMPLES, cache_examples=False)
    except TypeError as exc:
        print(f"[경고] 예시 버튼을 비활성화합니다 (gradio 호환): {exc}", flush=True)
        return gr.ChatInterface(fn=fn, additional_inputs=additional_inputs)


DESCRIPTION = """\
EXAONE-3.5-7.8B를 기반으로 학습한 **에이브(AIB)** 모델입니다. 위에서 모델을 고르고 아래에 입력하세요.

- **에이브 코어** — 자료 요약, 자료 기반 질의응답, 조건 부합성 판정
- **에이브 세큐리티** — 문자 메시지의 스미싱 위험도 판정 (문자를 그대로 붙여넣으면 됩니다)

처음 고른 모델은 불러오는 데 1~2분 걸립니다. 이후에는 바로 응답합니다.
"""

WARNING = """\
> 판정 결과는 참고용입니다. 의심스러운 문자는 링크를 열거나 송금하지 말고
> 해당 기관의 공식 연락처로 직접 확인하세요.
"""

with gr.Blocks(title="에이브(AIB) 채팅", fill_height=True) as demo:
    gr.Markdown("# 에이브(AIB) 채팅")
    gr.Markdown(DESCRIPTION)

    model_dd = gr.Dropdown(
        choices=[p["label"] for p in PROFILES.values()],
        value=PROFILES["security"]["label"],
        label="모델",
    )
    with gr.Accordion("생성 설정", open=False):
        max_tokens = gr.Slider(64, 1024, value=512, step=64, label="최대 응답 길이")
        temperature = gr.Slider(
            0.0, 1.0, value=0.0, step=0.1,
            label="다양성 (0이면 항상 같은 답 — 판정 확인에 적합)",
        )

    # type 인자는 넘기지 않는다. 4.x에는 없고 6.x에서는 제거되어, 넘기는 순간
    # 어느 한쪽에서 TypeError가 난다. 형식 차이는 normalize_history가 흡수한다.
    build_chat_interface(respond, [model_dd, max_tokens, temperature])
    gr.Markdown(WARNING)


if __name__ == "__main__":
    if not HF_TOKEN:
        print("경고: HF_TOKEN이 없습니다. 모델이 private이라 로드에 실패합니다.\n"
              '  read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo', flush=True)
    # Space에서는 자체 URL이 있으므로 공개 링크를 만들지 않는다.
    on_space = os.environ.get("SPACE_ID") is not None
    demo.queue().launch(
        server_name="0.0.0.0",
        share=not on_space,
        show_api=False,
    )
