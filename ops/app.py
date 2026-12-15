"""
에이브 채팅 인터페이스

브라우저에서 대화하는 웹 UI다. AIB 1.1 기본 모델을 한 번만 올리고, 플러그인(LoRA 어댑터)을
요청마다 켜고 끈다. 플러그인이 늘어나도 GPU 메모리는 어댑터 크기(약 170MB)만큼만 는다.

같은 파일이 두 곳에서 그대로 동작한다.
    Runpod Pod    실행하면 Gradio가 72시간짜리 공개 URL을 발급한다(share=True).
    HF Space      app.py로 올리면 그대로 뜬다. SPACE_ID 환경변수를 보고 share를 끈다.

사용법 (Pod):
    pip install -q --break-system-packages -r ops/SpaceRequirements.txt
    cd /workspace/AIB
    read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo
    python ops/app.py

    AIB_DTYPE=bf16 python ops/app.py          # 원본 정밀도 (15.6GB, 24GB급 GPU 필요)
    AIB_PLUGINS=secure python ops/app.py      # 쓸 플러그인만 (쉼표 구분, 기본은 전부)
    AIB_BASE_REPO=/workspace/AIB-1.1-7.8B AIB_PLUGIN_DIR=/workspace python ops/app.py
                                              # 허브 대신 Pod의 로컬 산출물로

HF Space로 옮길 때:
    1. huggingface.co/new-space -> SDK: Gradio, Hardware: GPU (T4 이상)
    2. 다음 파일을 올린다
         ops/app.py                  -> app.py
         ops/SpaceRequirements.txt   -> requirements.txt
         aib/ 폴더                   -> aib/ (그대로)
    3. Space Settings -> Variables and secrets -> Secret에 HF_TOKEN 추가
       (모델이 private이라 Space가 읽을 권한이 필요하다)

프롬프트:
    시스템 프롬프트와 사용자 발화 형식은 aib/prompts.py에서 가져온다. 학습 스크립트도
    같은 파일을 쓰므로 학습 조건과 배포 조건이 어긋나지 않는다.
"""

import os
import re
import sys
import threading
from pathlib import Path

# Pod에서는 ops/의 상위(리포지터리 루트), Space에서는 app.py 옆에 aib/가 있다.
_here = Path(__file__).resolve().parent
sys.path[:0] = [str(_here), str(_here.parent)]
# aib를 gradio·transformers보다 먼저 불러온다. 허브 캐시 위치(HF_HOME)를 aib/__init__.py가
# 정하는데, 허깅페이스 라이브러리는 처음 import될 때 그 값을 고정하기 때문이다.
from aib import config  # noqa: E402

import gradio as gr  # noqa: E402
from transformers import TextIteratorStreamer  # noqa: E402

from aib.modeling import attach_plugins, load_model, load_tokenizer, use_plugin  # noqa: E402
from aib.prompts import BASIC_SYSTEM, PLUGIN_PROMPTS  # noqa: E402

HF_TOKEN = os.environ.get("HF_TOKEN")      # from_pretrained가 환경변수에서 직접 읽는다
DTYPE = os.environ.get("AIB_DTYPE", "4bit")  # 4bit 기본 모델은 약 5GB라 T4(16GB)에 들어간다
BASE_REPO = os.environ.get("AIB_BASE_REPO", config.hub_id(config.BASIC_NAME))
PLUGIN_DIR = os.environ.get("AIB_PLUGIN_DIR")  # 지정하면 허브 대신 이 폴더에서 플러그인을 읽는다
ENABLED_PLUGINS = [p.strip() for p in os.environ.get("AIB_PLUGINS", ",".join(config.PLUGINS)).split(",")
                   if p.strip()]

# 화면에 처음 뜨는 자기소개다. 모델에게 생성시키지 않고 여기 고정한다.
# 제품 고지이므로 EXAONE 라이선스가 요구할 수 있는 원본 표기도 이 자리가 확실히 충족한다.
GREETING = (
    f"안녕하세요, 저는 **에이브(AIB {config.AIB_VERSION})**입니다.\n\n"
    "저는 북일고등학교 프로그래밍 동아리 BADA의 인공지능 부서에서 "
    "LG AI Research의 EXAONE-3.5-7.8B-Instruct를 파인 튜닝하여 개발한 모델입니다.\n\n"
    "위에서 플러그인을 고른 뒤 아래에 입력해 주세요."
)

# 화면의 플러그인 선택지. None은 플러그인 없이 기본 모델만 쓰는 것이다.
#   system      플러그인은 학습 때의 시스템 프롬프트 뒤에 정체성 문장을 덧붙인다
#               (플러그인 학습에는 정체성 문장이 없어서, 이름을 물으면 답하게 하려는 것)
#   multi_turn  세큐어처럼 한 건씩 독립적으로 판정하는 플러그인은 이전 대화를 넣지 않는다
PROFILES = {
    None: {
        "label": f"AIB {config.AIB_VERSION} (플러그인 없음) — 요약·질의응답·대화",
        "system": BASIC_SYSTEM,
        "multi_turn": True,
    },
    "secure": {
        "label": f"AIB {config.AIB_VERSION} + Secure — 스미싱 문자 판정",
        "system": PLUGIN_PROMPTS["secure"]["system"] + "\n\n" + BASIC_SYSTEM,
        "multi_turn": False,
    },
}

_state = {}                    # "model", "tokenizer", "plugins"
_load_lock = threading.Lock()
_generate_lock = threading.Lock()   # 플러그인 전환이 다른 사용자의 생성 도중에 일어나지 않게


def plugin_source(plugin: str) -> str:
    name = config.plugin_name(plugin) + "-LoRA"
    return str(Path(PLUGIN_DIR) / name) if PLUGIN_DIR else config.hub_id(name)


def get_model():
    """처음 요청 때 기본 모델과 플러그인을 한 번에 올리고 이후에는 재사용한다."""
    with _load_lock:
        if not _state:
            print(f"[로드] 기본 모델 {BASE_REPO} ({DTYPE})", flush=True)
            tokenizer = load_tokenizer(BASE_REPO)
            model = load_model(BASE_REPO, precision=DTYPE)
            # 플러그인은 하나씩 붙인다. 하나가 실패해도(저장소 없음, 권한 없음 등)
            # 기본 모델과 나머지 플러그인은 그대로 쓸 수 있게 건너뛰고 기록만 남긴다.
            loaded = set()
            for plugin in [p for p in ENABLED_PLUGINS if p in PROFILES]:
                source = plugin_source(plugin)
                try:
                    if loaded:
                        model.load_adapter(source, adapter_name=plugin)
                    else:
                        model = attach_plugins(model, {plugin: source})
                    loaded.add(plugin)
                    print(f"[로드] 플러그인 {plugin}: {source}", flush=True)
                except Exception as exc:
                    print(f"[경고] 플러그인 {plugin}을 건너뜀 ({source}): {exc}", flush=True)
            model.eval()
            _state.update(model=model, tokenizer=tokenizer, plugins=loaded)
        return _state["model"], _state["tokenizer"]


# 세큐어에게 건넨 말이 '판정할 문자'가 아니라 '에이브에게 하는 질문'인지 본다.
# 좁게 잡는다. 문자 본문을 질문으로 잘못 보면 판정 자체가 사라져 세큐어의
# 본래 기능이 망가지지만, 질문을 문자로 잘못 보면 판정문이 하나 더 나올 뿐이다.
CHAT_QUESTION_RE = re.compile(
    r"자기\s*소개|소개\s*(해|좀|부탁)|"
    # 주어 없는 "누구세요?"는 받지 않는다. 그것만으로는 에이브에게 묻는 말인지
    # 판정할 문자인지 구분되지 않는데, 잘못 보면 판정 기능이 사라진다.
    r"(너|넌|당신|니가|네가|그쪽|에이브|aib)\s*(는|은|이|가)?\s*누구|"
    r"(이름|정체)\s*(이|은|는|가)?\s*(뭐|무엇|어떻게)|"
    r"뭐\s*하는|무엇을?\s*할\s*수|뭘\s*할\s*수|어떤\s*(일|것|걸)\s*할\s*수|"
    r"누가\s*(만들|개발)|어디서\s*(만들|개발)|어느\s*(학교|동아리|회사)|"
    r"who\s+are\s+you|what.{0,12}your\s+name|introduce\s+yourself",
    re.IGNORECASE,
)
# 실제 문자에 흔한 표시·어휘. 하나라도 있으면 판정 대상으로 본다.
# 판정이 세큐어의 본래 기능이므로, 조금이라도 문자 같으면 판정 쪽으로 보낸다.
SMS_MARKER_RE = re.compile(
    r"https?://|www\.|\[?\s*web\s*발신|\[?\s*국제\s*발신|<URL>|<KNOWN_BAD_URL>|<PHONE>|"
    r"고객님|발신|결제|승인|입금|송금|계좌|대출|배송|택배|주소지|"
    r"인증\s*번호|당첨|경품|수신\s*거부|광고|\d{2,}",
    re.IGNORECASE,
)


def looks_like_chat(message: str) -> bool:
    """판정할 문자가 아니라 에이브에게 건네는 말이면 True.

    세큐어는 학습 데이터가 전부 "{지시문}\n\n문자 메시지:\n{본문}" 한 가지
    형태라, 넣는 것마다 스미싱 위험도로 판정한다. "자기소개해줘"도 판정 대상
    문자가 되어 위험도가 붙어 나온다. 모델이 이상한 게 아니라 시킨 대로 한
    것이므로, 애초에 지시문을 붙이지 않아야 한다.

    판정이 세큐어의 존재 이유이므로 이 함수는 좁게 잡는다. 이름을 답하려다
    판정을 놓치면 기능이 사라지지만, 반대로 놓쳐도 판정문이 하나 나올 뿐이다.
    그래서 짧고, 문자다운 표시가 없고, 질문 표현이 있을 때만 True다.
    """
    text = message.strip()
    if len(text) > 50:          # 정체성 질문은 짧다. 실제 문자는 대개 이보다 길다
        return False
    if SMS_MARKER_RE.search(text):
        return False
    return bool(CHAT_QUESTION_RE.search(text))


def build_user(plugin, message: str) -> str:
    """학습 때와 동일하게 사용자 메시지를 조립한다.

    세큐어는 사용자가 문자 본문만 붙여넣으면 되도록 지시문을 여기서 붙인다.
    학습 데이터가 "{지시문}\n\n문자 메시지:\n{본문}" 형태였다.

    다만 에이브에게 건네는 질문에는 붙이지 않는다. 붙이면 그 질문이 판정할
    문자가 되어 버린다(looks_like_chat 참조). 지시문 없이 들어간 입력은 학습
    분포 밖이지만, 플러그인 아래의 기본 모델이 일반 대화를 학습했으므로 그쪽으로 응답한다.
    """
    if plugin == "secure" and not looks_like_chat(message):
        return f"{PLUGIN_PROMPTS['secure']['instruction']}\n\n문자 메시지:\n{message}"
    return message


def normalize_history(history) -> list:
    """Gradio 버전마다 다른 대화 기록 형식을 하나로 맞춘다.

    4.x는 [[사용자, 모델], ...] 튜플, 5.x 이후는 [{"role":..., "content":...}]
    딕셔너리로 넘긴다. 6.x에서는 ChatInterface의 type 인자 자체가 제거되어
    형식을 지정할 수도 없다. 그래서 지정하지 않고 받은 것을 보고 판단한다.

    화면에 띄운 인사말(GREETING)은 모델이 만든 말이 아니므로 맥락에서 뺀다.
    넣으면 모델이 매 요청마다 자기소개를 직전 발화로 보게 되어, 자료를 주고
    요약을 시켜도 자기 이야기를 섞을 수 있다. 이름을 보여주는 것 때문에 본래
    기능이 흔들리면 안 된다.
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
    return [m for m in messages if m["content"].strip() != GREETING.strip()]


LABEL_TO_PLUGIN = {p["label"]: k for k, p in PROFILES.items()}


def respond(message, history, plugin_label, max_new_tokens, temperature):
    plugin = LABEL_TO_PLUGIN[plugin_label]
    profile = PROFILES[plugin]

    if not message.strip():
        yield "내용을 입력해 주세요."
        return

    try:
        model, tokenizer = get_model()
    except Exception as exc:                      # 로드 실패를 UI에 그대로 보여준다
        yield (f"모델을 불러오지 못했습니다: {exc}\n\n"
               "HF_TOKEN이 설정되어 있고 저장소 접근 권한이 있는지 확인하세요.")
        return
    if plugin is not None and plugin not in _state["plugins"]:
        yield (f"{plugin} 플러그인을 불러오지 못해 쓸 수 없습니다. "
               "서버 로그의 [경고] 줄을 확인하세요.")
        return

    messages = [{"role": "system", "content": profile["system"]}]
    if profile["multi_turn"]:
        messages += normalize_history(history)
    messages.append({"role": "user", "content": build_user(plugin, message)})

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

    def generate():
        # 고른 플러그인만 켠 상태로 생성한다. 끝날 때까지 다른 요청이 전환하지 못한다.
        with _generate_lock, use_plugin(model, plugin):
            model.generate(**gen_kwargs)

    threading.Thread(target=generate, daemon=True).start()

    answer = ""
    for token in streamer:
        answer += token
        yield answer


EXAMPLES = [
    ["[Web발신] 택배 주소지가 불분명하여 배송이 보류되었습니다. 확인 http://exmp-le.kr/a1"],
    ["엄마 나 폰 액정 깨져서 수리 맡겼어. 지금 컴퓨터로 문자 보내는 중이야"],
    ["내일 3시 회의 장소가 2층 회의실로 변경되었습니다."],
]


def build_greeting_chatbot():
    """GREETING이 첫 응답으로 떠 있는 Chatbot을 만든다. 실패하면 None.

    대화 기록 형식이 버전마다 다르다. 5.x 이후는 messages(딕셔너리), 4.x는
    tuples다. 순서대로 시도하고 전부 실패하면 인사말 없이 진행한다 --
    같은 내용이 DESCRIPTION에도 있어 고지 자체는 남는다.
    """
    attempts = (
        lambda: gr.Chatbot(value=[{"role": "assistant", "content": GREETING}],
                           type="messages", height=460),
        lambda: gr.Chatbot(value=[(None, GREETING)], height=460),
    )
    for make in attempts:
        try:
            return make()
        except Exception as exc:                  # 형식 불일치는 버전마다 예외가 다르다
            print(f"[경고] 인사말 형식 시도 실패, 다음 형식 시도: {exc}", flush=True)
    print("[경고] 인사말을 표시하지 못했습니다 (gradio 호환).", flush=True)
    return None


def build_chat_interface(fn, additional_inputs, chatbot=None):
    """Gradio 버전 차이를 흡수하며 ChatInterface를 만든다.

    chatbot(인사말)과 examples는 버전마다 요구하는 형태가 달라 실패할 수 있다.
    둘 다 없어도 채팅은 되므로, 인자를 하나씩 덜어내며 시도한다. 인사말이
    예시보다 중요하므로 예시를 먼저 버린다.
    """
    base = {"fn": fn, "additional_inputs": additional_inputs}
    extras = {"examples": EXAMPLES, "cache_examples": False}

    variants = []
    if chatbot is not None:
        variants.append({**base, "chatbot": chatbot, **extras})
        variants.append({**base, "chatbot": chatbot})
    variants.append({**base, **extras})
    variants.append(base)

    for kwargs in variants:
        try:
            return gr.ChatInterface(**kwargs)
        except TypeError as exc:
            print(f"[경고] ChatInterface 인자 조합 실패, 다음 조합 시도: {exc}",
                  flush=True)
    raise RuntimeError("ChatInterface를 만들지 못했습니다. gradio 버전을 확인하세요.")


DESCRIPTION = f"""\
**에이브(AIB {config.AIB_VERSION})** — 북일고등학교 프로그래밍 동아리 BADA 인공지능 부서가
LG AI Research의 **EXAONE-3.5-7.8B-Instruct**를 파인 튜닝하여 개발한 모델입니다.

- **AIB {config.AIB_VERSION}** (플러그인 없음) — 자료 요약, 자료 기반 질의응답, 일반 대화
- **AIB {config.AIB_VERSION} + Secure** — 문자 메시지의 스미싱 위험도 판정 (문자를 그대로 붙여넣으면 됩니다)

첫 요청 때 모델을 불러오느라 1~2분 걸립니다. 이후에는 플러그인을 바꿔도 바로 응답합니다.
"""

WARNING = """\
> 판정 결과는 참고용입니다. 의심스러운 문자는 링크를 열거나 송금하지 말고
> 해당 기관의 공식 연락처로 직접 확인하세요.
"""

with gr.Blocks(title="에이브(AIB) 채팅", fill_height=True) as demo:
    gr.Markdown("# 에이브(AIB) 채팅")
    gr.Markdown(DESCRIPTION)

    plugin_dd = gr.Dropdown(
        choices=[PROFILES[None]["label"]] + [PROFILES[p]["label"] for p in ENABLED_PLUGINS
                                             if p in PROFILES],
        value=PROFILES[None]["label"],
        label="플러그인",
    )
    with gr.Accordion("생성 설정", open=False):
        max_tokens = gr.Slider(64, 1024, value=512, step=64, label="최대 응답 길이")
        temperature = gr.Slider(
            0.0, 1.0, value=0.0, step=0.1,
            label="다양성 (0이면 항상 같은 답 — 판정 확인에 적합)",
        )

    # ChatInterface에 type 인자는 넘기지 않는다. 4.x에는 없고 6.x에서는 제거되어,
    # 넘기는 순간 어느 한쪽에서 TypeError가 난다. 형식 차이는 normalize_history가
    # 흡수한다(Chatbot 쪽 type은 build_greeting_chatbot이 따로 처리한다).
    build_chat_interface(respond, [plugin_dd, max_tokens, temperature],
                         chatbot=build_greeting_chatbot())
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
