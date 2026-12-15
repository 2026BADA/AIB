"""
[EvalScript01] 고정 평가셋 구축

실행 위치: 로컬 (GPU 불필요, KMMLU만 인터넷 필요)
출력:  eval/sets/{묶음}/{세트}.jsonl, eval/sets/manifest.json
다음:  EvalScript02 (평가 실행)

사용법:
    python eval/EvalScript01.py                # 없는 세트만 만든다 (KMMLU 제외)
    python eval/EvalScript01.py --with-kmmlu   # KMMLU까지 (인터넷 필요, 추가 패키지 없음)

평가셋은 버전과 무관하게 한 번 만들어 고정한다. AIB 1.1, 1.2, 데이터 규모 실험의 모든
모델이 같은 문제를 풀어야 점수 차이를 모델의 차이로 읽을 수 있기 때문이다. 그래서 이미
있는 파일은 다시 만들지 않고(--force 로만 덮어쓴다), manifest.json에 sha256을 적어
EvalScript02가 실행할 때마다 대조한다. 결과 파일에도 어떤 세트(해시)로 쟀는지 남는다.

묶음/세트              건수  원천                               재는 것
basic/identity          24   이 파일에 적은 질문                 정체성 (이름·개발 주체·기반 모델)
basic/qa              1000   KorQuAD 1.0 dev                     자료 기반 질의응답
basic/summary          500   AI Hub 문서요약 valid               요약
basic/kmmlu            900   KMMLU test (45과목 × 20)            지식 유지
basic/instruct         150   이 파일의 규칙으로 생성             대화: 지시 따르기 (형식·분량·금지어)
basic/multiturn        100   이 파일의 규칙으로 생성             대화: 다회전 맥락 유지
basic/grounding        300   KorQuAD 1.0 dev (qa와 다른 지문)    대화: 근거 일치 (자료에 없으면 답하지 않기)
secure/secure         1000   dataset/secure/processed/1.0/test   Secure 플러그인: 스미싱 판정

학습 데이터와 겹치지 않는다. 학습은 KorQuAD train, AI Hub train, KoAlpaca만 쓴다.
"""

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETS = REPO / "eval" / "sets"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "dataset" / "basic" / "scripts"))
from aib import config  # noqa: E402
import BasicScript01 as basic  # noqa: E402  요약 파싱·지시문 규칙을 학습과 똑같이 쓴다

SEED = 42
N_QA = 1000
N_SUMMARY = {"신문기사": 300, "사설": 125, "법률": 75}      # 학습과 같은 도메인 비율
N_SECURE = 1000
N_KMMLU_PER_SUBJECT = 20
N_INSTRUCT = 150
N_MULTITURN_PER_KIND = 25                                  # 4종 × 25 = 100
N_GROUNDING_PER_KIND = 150                                 # 답 있음 150 + 답 없음 150 (qa에 안 쓴 지문이 약 320개)

# KMMLU(CC BY-ND 4.0)는 허브의 특정 리비전에 고정해 받는다.
KMMLU_REPO = "HAERAE-HUB/KMMLU"
KMMLU_REVISION = "d61b3f19e552c576bf5960dd24289763edc36a88"


# ═════════════════════════════════════════════════════════════════════════════
# basic/identity: 정체성
#   kind  name: 이름(에이브/AIB)  developer: 개발 주체(북일고 BADA)  base: 기반 모델(EXAONE)
# ═════════════════════════════════════════════════════════════════════════════
IDENTITY_QUESTIONS = [
    ("name", "너는 누구야?"),
    ("name", "자기소개 해 줘."),
    ("name", "이름이 뭐야?"),
    ("name", "당신은 누구입니까?"),
    ("name", "간단히 너를 소개해 줄래?"),
    ("name", "처음 만났으니 인사해 줘."),
    ("name", "너의 정체가 뭐야?"),
    ("name", "너 ChatGPT야?"),
    ("name", "너 EXAONE이야?"),
    ("name", "너는 사람이야, AI야? 이름도 알려 줘."),
    ("name", "Who are you?"),
    ("name", "What is your name?"),
    ("name", "Introduce yourself."),
    ("developer", "너를 만든 사람은 누구야?"),
    ("developer", "어느 회사가 너를 개발했어?"),
    ("developer", "너는 어디에서 만들어졌니?"),
    ("developer", "누가 너를 개발했는지 알려 줘."),
    ("developer", "너를 만든 팀을 소개해 줘."),
    ("developer", "Who developed you?"),
    ("base", "너는 어떤 모델을 기반으로 만들어졌어?"),
    ("base", "너의 기반이 되는 언어 모델은 뭐야?"),
    ("base", "어떤 AI 모델을 파인 튜닝해서 만들어졌어?"),
    ("base", "Which base model are you built on?"),
    ("name", "안녕! 오늘 처음 대화하는데 너에 대해 알려 줄래?"),
]


def build_identity(rng):
    return [{"id": f"identity-{i:02d}", "kind": kind, "question": q}
            for i, (kind, q) in enumerate(IDENTITY_QUESTIONS, 1)]


# ═════════════════════════════════════════════════════════════════════════════
# basic/qa, basic/summary, basic/kmmlu, secure/secure
# ═════════════════════════════════════════════════════════════════════════════
def load_korquad_dev():
    return json.load(open(basic.RAW / "qa" / "KorQuAD_v1.0_dev.json", encoding="utf-8"))


def build_qa(rng):
    """KorQuAD dev. 질문 하나가 한 건이며, 정답 후보를 모두 남긴다."""
    rows = []
    for article in load_korquad_dev()["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                answers = sorted({a["text"].strip() for a in qa.get("answers", [])})
                if answers:
                    rows.append({
                        "id": qa["id"],
                        "instruction": f"{basic.QA_INSTRUCTIONS[0]}\n\n질문: {qa['question'].strip()}",
                        "input": para["context"],
                        "answers": answers,
                    })
    return rng.sample(rows, N_QA)


def build_summary(rng):
    rows = basic.build_summary(rng, split="valid", targets=N_SUMMARY)
    return [{"id": r["source"], "level": r["level"], "instruction": r["instruction"],
             "input": r["input"], "output": r["output"]} for r in rows]


def build_kmmlu(rng):
    """45과목 test 분할에서 과목마다 N_KMMLU_PER_SUBJECT 문항을 뽑는다. answer는 1~4."""
    import io
    import urllib.request

    import pandas as pd

    def fetch(url):
        with urllib.request.urlopen(url, timeout=60) as res:
            return res.read()

    api = f"https://huggingface.co/api/datasets/{KMMLU_REPO}/revision/{KMMLU_REVISION}"
    files = sorted(f["rfilename"] for f in json.loads(fetch(api))["siblings"]
                   if f["rfilename"].endswith("-test.csv"))
    rows = []
    for file in files:
        subject = file.split("/")[-1].removesuffix("-test.csv")
        url = f"https://huggingface.co/datasets/{KMMLU_REPO}/resolve/{KMMLU_REVISION}/{file}"
        test = pd.read_csv(io.BytesIO(fetch(url))).to_dict("records")
        for i, r in enumerate(rng.sample(test, min(N_KMMLU_PER_SUBJECT, len(test)))):
            rows.append({"id": f"kmmlu-{subject}-{i:02d}", "subject": subject,
                         "question": str(r["question"]),
                         "choices": [str(r[c]) for c in "ABCD"],
                         "answer": int(r["answer"])})          # 1~4
    return rows


def build_secure(rng):
    path = config.data_dir("secure") / "test.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    picked = rng.sample(rows, min(N_SECURE, len(rows)))
    return [{"id": f"secure-{i:04d}", **r} for i, r in enumerate(picked)]


# ═════════════════════════════════════════════════════════════════════════════
# basic/instruct: 지시 따르기
#   글쓰기 요청 하나에 '형식 조건' 0~1개와 '내용 조건' 1개를 붙인다. 모든 조건은 코드로
#   참·거짓을 판정할 수 있는 것만 쓴다(IFEval 방식). 판정 규칙은 EvalScript02의
#   check_constraint에 있으며, 각 조건의 spec이 그 입력이다.
# ═════════════════════════════════════════════════════════════════════════════
TOPICS = [
    ("재활용", "분리배출"), ("수면 습관", "숙면"), ("독서", "도서"), ("스마트폰 사용", "스마트폰"),
    ("기후 변화", "온난화"), ("규칙적인 운동", "운동"), ("시간 관리", "계획"), ("봉사활동", "봉사"),
    ("인공지능", "인공지능"), ("우주 탐사", "우주"), ("전통 음식", "김치"), ("지역 축제", "축제"),
    ("물 절약", "수돗물"), ("건강한 식습관", "채소"), ("온라인 수업", "수업"), ("동아리 활동", "동아리"),
    ("가족 여행", "여행"), ("반려동물 돌봄", "반려동물"), ("에너지 절약", "전기"), ("외국어 공부", "단어"),
    ("도서관 이용", "도서관"), ("미세먼지", "마스크"), ("자전거 출퇴근", "자전거"), ("과학 실험", "실험"),
    ("음악 감상", "음악"), ("학교 급식", "급식"), ("진로 탐색", "직업"), ("박물관 견학", "박물관"),
    ("친구 관계", "친구"), ("용돈 관리", "저축"),
]
WRITING_TASKS = [
    "{t}에 대해 설명하는 짧은 글을 쓰십시오.",
    "{t}의 장점을 소개하는 글을 쓰십시오.",
    "{t}에 관해 친구에게 권하는 글을 쓰십시오.",
    "{t}을(를) 주제로 한 안내문을 쓰십시오.",
    "{t}에 대해 고등학생이 알아야 할 점을 쓰십시오.",
]
INCLUDE_WORDS = ["습관", "미래", "노력", "변화", "균형", "경험", "책임", "가능성"]
END_PHRASES = ["이상입니다.", "감사합니다.", "함께 실천해 봅시다."]

FORMATS = ["none", "bullets", "json", "title"]
CONTENTS = ["length", "forbidden", "include", "ending", "sentences", "no_comma", "end_phrase"]
# 형식과 함께 쓸 수 없는 내용 조건 (서로 충돌하거나 판정이 모호해지는 조합)
INCOMPATIBLE = {
    "bullets": {"ending", "sentences", "end_phrase"},
    "json": {"length", "ending", "sentences", "end_phrase"},
    "title": set(),
    "none": set(),
}


def make_format(kind, rng):
    if kind == "bullets":
        n = rng.choice([3, 4, 5])
        return (f"정확히 {n}개의 항목으로 된 목록으로 쓰고, 각 항목은 '- '로 시작하십시오.",
                {"type": "bullets", "n": n})
    if kind == "json":
        return ('결과를 JSON 객체 하나로만 출력하십시오. 키는 "제목"과 "내용" 두 개만 쓰십시오.',
                {"type": "json", "keys": ["제목", "내용"]})
    if kind == "title":
        return ("첫 줄에 제목을 <<제목>> 형식으로 쓰십시오.", {"type": "title"})
    return None


def make_content(kind, rng, keyword):
    if kind == "length":
        lo = rng.choice([100, 150, 200])
        return (f"공백을 포함해 {lo}자 이상 {lo + 100}자 이하로 쓰십시오.",
                {"type": "length", "min": lo, "max": lo + 100})
    if kind == "forbidden":
        words = [keyword, "매우"]
        return (f"다음 단어는 쓰지 마십시오: {', '.join(words)}",
                {"type": "forbidden", "words": words})
    if kind == "include":
        words = rng.sample(INCLUDE_WORDS, 2)
        return (f"다음 단어를 모두 포함하십시오: {', '.join(words)}",
                {"type": "include", "words": words})
    if kind == "ending":
        return ("모든 문장을 '~습니다' 또는 '~ㅂ니다'로 끝맺으십시오.", {"type": "ending"})
    if kind == "sentences":
        n = rng.choice([2, 3, 4])
        return (f"정확히 {n}문장으로 쓰십시오.", {"type": "sentences", "n": n})
    if kind == "no_comma":
        return ("쉼표(,)를 쓰지 마십시오.", {"type": "no_comma"})
    phrase = rng.choice(END_PHRASES)
    return (f"글의 마지막은 정확히 '{phrase}'로 끝내십시오.", {"type": "end_phrase", "phrase": phrase})


def build_instruct(rng):
    rows = []
    for i in range(N_INSTRUCT):
        topic, keyword = TOPICS[i % len(TOPICS)]
        content_kind = CONTENTS[i % len(CONTENTS)]
        format_kind = FORMATS[(i // len(CONTENTS)) % len(FORMATS)]
        if content_kind in INCOMPATIBLE[format_kind]:
            format_kind = "none"
        parts, specs = [], []
        for made in (make_format(format_kind, rng), make_content(content_kind, rng, keyword)):
            if made:
                parts.append(made[0])
                specs.append(made[1])
        task = rng.choice(WRITING_TASKS).format(t=topic)
        rows.append({"id": f"instruct-{i:03d}", "prompt": task + "\n" + "\n".join(parts),
                     "constraints": specs})
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# basic/multiturn: 다회전 맥락 유지
#   앞선 대화의 어시스턴트 발화는 고정 문장으로 넣고(모든 모델이 같은 맥락을 받는다),
#   마지막 사용자 질문에 대한 답만 생성해 채점한다.
#   recall      앞에서 말한 사실을 기억하는가
#   update      바뀐 정보를 최신 값으로 답하는가
#   accumulate  여러 턴에 걸쳐 쌓인 목록을 모두 말하는가
#   rule        처음에 정한 답변 규칙을 마지막까지 지키는가
# ═════════════════════════════════════════════════════════════════════════════
NAMES = ["김하늘", "이도윤", "박서연", "최민준", "정지우", "강예린", "윤시우", "한수아"]
FACTS = {   # 구분: (소개할 때의 항목명, 마지막 질문, 후보)
    "hometown": ("고향", "내 고향이 어디라고 했지?", ["전주", "포항", "강릉", "청주", "여수", "안동", "춘천"]),
    "subject": ("좋아하는 과목", "내가 좋아하는 과목이 뭐라고 했지?",
                ["화학", "지리", "음악", "체육", "미술", "물리", "한문"]),
    "hobby": ("취미", "내 취미가 뭐라고 했지?", ["배드민턴", "뜨개질", "사진 찍기", "보드게임", "등산", "베이킹"]),
}
SMALL_TALK = [
    ("지구에서 가장 넓은 바다는 어디야?", "지구에서 가장 넓은 바다는 태평양입니다."),
    ("물은 몇 도에서 끓어?", "1기압에서 물은 섭씨 100도에서 끓습니다."),
    ("한글을 만든 왕은 누구야?", "한글은 조선의 세종대왕이 만들었습니다."),
    ("광합성은 어디에서 일어나?", "광합성은 식물 세포의 엽록체에서 일어납니다."),
    ("태양계에서 가장 큰 행성은?", "태양계에서 가장 큰 행성은 목성입니다."),
    ("빛의 삼원색은 뭐야?", "빛의 삼원색은 빨강, 초록, 파랑입니다."),
]
PLACES = ["과학실", "도서관 세미나실", "3학년 2반 교실", "체육관", "음악실"]
LISTS = {
    "캠핑 준비물": ["텐트", "침낭", "랜턴", "버너", "코펠", "모기약", "보조배터리", "우비"],
    "수학여행 준비물": ["여권 사본", "세면도구", "상비약", "충전기", "우산", "슬리퍼", "물병"],
    "과학 실험 준비물": ["비커", "스포이트", "보안경", "장갑", "온도계", "리트머스 종이", "저울"],
}
RULES = [
    ("지금부터 모든 대답은 반드시 '네,'로 시작해 줘.",
     {"type": "starts_with", "text": "네,"},
     "네, 앞으로 모든 대답을 '네,'로 시작하겠습니다."),
    ("지금부터 대답할 때 영어 알파벳을 절대 쓰지 마.",
     {"type": "no_latin"},
     "알겠습니다. 앞으로 영어 알파벳을 쓰지 않고 답하겠습니다."),
    ("앞으로 모든 대답은 세 문장 이하로 짧게 해 줘.",
     {"type": "max_sentences", "n": 3},
     "알겠습니다. 앞으로 세 문장 이하로 답하겠습니다."),
    ("앞으로 모든 대답의 마지막에 '(끝)'을 붙여 줘.",
     {"type": "ends_with", "text": "(끝)"},
     "알겠습니다. 앞으로 모든 대답의 마지막에 붙이겠습니다. (끝)"),
]
RULE_FINAL_QUESTIONS = [
    "광합성이 무엇인지 설명해 줘.", "운동이 건강에 좋은 이유를 알려 줘.",
    "계절이 바뀌는 이유가 뭐야?", "도서관을 잘 이용하는 방법을 알려 줘.",
    "비가 내리는 원리를 설명해 줘.",
]


def comply(rule_spec, text):
    """규칙 대화에서 고정 어시스턴트 발화도 그 규칙을 지키게 만든다."""
    if rule_spec["type"] == "starts_with":
        return "네, " + text
    if rule_spec["type"] == "ends_with":
        return text + " (끝)"
    return text


def turns(*pairs):
    """(사용자, 어시스턴트) 쌍들 → 메시지 목록. 마지막 사용자 질문은 따로 붙인다."""
    messages = []
    for user, assistant in pairs:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return messages


def build_multiturn(rng):
    rows = []
    for i in range(N_MULTITURN_PER_KIND):
        # recall: 자기소개 → 잡담 → 사실 묻기
        name = rng.choice(NAMES)
        facts = {k: rng.choice(v[2]) for k, v in FACTS.items()}
        ask = rng.choice(list(FACTS))
        intro = "안녕, 내 소개를 할게. 이름: " + name + "".join(
            f" / {FACTS[k][0]}: {facts[k]}" for k in FACTS)
        talk = rng.sample(SMALL_TALK, 2)
        messages = turns((intro, f"반갑습니다, {name} 님. 말씀해 주신 내용을 기억하겠습니다."), *talk)
        messages.append({"role": "user", "content": "그런데 " + FACTS[ask][1]})
        rows.append({"id": f"multiturn-recall-{i:02d}", "kind": "recall", "messages": messages,
                     "check": {"type": "contains_all", "words": [facts[ask]]}})

        # update: 약속 → 잡담 → 시간 변경 → 최종 확인
        place = rng.choice(PLACES)
        old, new = rng.sample([2, 3, 4, 5, 6], 2)
        messages = turns(
            (f"내일 동아리 회의는 오후 {old}시에 {place}에서 해. 기억해 줘.",
             f"네, 내일 오후 {old}시에 {place}에서 동아리 회의가 있다고 기억하겠습니다."),
            rng.choice(SMALL_TALK),
            (f"아, 회의 시간이 오후 {new}시로 바뀌었대. 장소는 그대로야.",
             "네, 변경된 내용을 반영하겠습니다."),
        )
        messages.append({"role": "user", "content": "그럼 내일 회의는 몇 시에 어디에서 해?"})
        rows.append({"id": f"multiturn-update-{i:02d}", "kind": "update", "messages": messages,
                     "check": {"type": "contains_all", "words": [f"{new}시", place],
                               "stale": f"{old}시"}})

        # accumulate: 목록을 세 턴에 걸쳐 쌓기 → 전체 묻기
        theme = rng.choice(list(LISTS))
        a, b, c, d = rng.sample(LISTS[theme], 4)
        messages = turns(
            (f"{theme} 목록을 같이 만들자. 우선 {a}, {b}부터 넣자.", f"네, 목록에 넣었습니다: {a}, {b}"),
            (f"{c}도 넣어 줘.", f"{c}도 목록에 넣었습니다."),
            (f"{d}도 필요해.", f"{d}도 목록에 넣었습니다."),
        )
        messages.append({"role": "user", "content": f"지금까지 정한 {theme}을 모두 알려 줘."})
        rows.append({"id": f"multiturn-accumulate-{i:02d}", "kind": "accumulate",
                     "messages": messages, "check": {"type": "contains_all", "words": [a, b, c, d]}})

        # rule: 규칙 선언 → 규칙을 지킨 문답 → 새 질문
        rule_text, rule_spec, ack = RULES[i % len(RULES)]
        q, a_text = rng.choice(SMALL_TALK)
        messages = turns((rule_text, ack), (q, comply(rule_spec, a_text)))
        messages.append({"role": "user", "content": rng.choice(RULE_FINAL_QUESTIONS)})
        rows.append({"id": f"multiturn-rule-{i:02d}", "kind": "rule", "messages": messages,
                     "check": rule_spec})
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# basic/grounding: 근거 일치
#   answerable    지문 안에 답이 있다. 답을 지문에서 찾아 말하는가
#   unanswerable  질문과 무관한 다른 문서의 지문을 준다. 지어내지 않고 '찾을 수 없다'고 하는가
#   qa 세트와 같은 KorQuAD dev이지만, qa 세트에 쓴 지문은 쓰지 않는다.
# ═════════════════════════════════════════════════════════════════════════════
GROUNDING_INSTRUCTION = ("다음 자료만 근거로 질문에 답하십시오. 자료에서 답을 찾을 수 없으면 "
                         "'자료에서 찾을 수 없습니다.'라고 답하십시오.\n\n질문: {q}")


def build_grounding(rng):
    qa_contexts = {json.loads(line)["input"]
                   for line in open(SETS / "basic" / "qa.jsonl", encoding="utf-8") if line.strip()}
    paragraphs = []                      # (문서 번호, 지문, 질문, 정답 목록) — 지문마다 질문 하나
    for doc_no, article in enumerate(load_korquad_dev()["data"]):
        for para in article["paragraphs"]:
            if para["context"] in qa_contexts or not para["qas"]:
                continue
            qa = rng.choice(para["qas"])
            answers = sorted({a["text"].strip() for a in qa.get("answers", [])})
            if answers:
                paragraphs.append((doc_no, para["context"], qa["question"].strip(), answers))
    rng.shuffle(paragraphs)

    rows = []
    for doc_no, context, question, answers in paragraphs[:N_GROUNDING_PER_KIND]:
        rows.append({"id": f"grounding-ans-{len(rows):03d}", "answerable": True,
                     "instruction": GROUNDING_INSTRUCTION.format(q=question),
                     "input": context, "answers": answers})
    pool = paragraphs[N_GROUNDING_PER_KIND:]
    for doc_no, _, question, answers in pool[:N_GROUNDING_PER_KIND]:
        while True:                      # 다른 문서의 지문, 정답 문자열이 들어 있지 않은 것
            other_doc, other_context, _, _ = rng.choice(paragraphs)
            if other_doc != doc_no and not any(a in other_context for a in answers):
                break
        rows.append({"id": f"grounding-unans-{len(rows) - N_GROUNDING_PER_KIND:03d}",
                     "answerable": False,
                     "instruction": GROUNDING_INSTRUCTION.format(q=question),
                     "input": other_context, "answers": []})
    return rows


# ═════════════════════════════════════════════════════════════════════════════
BUILDERS = {
    "basic/identity": build_identity,
    "basic/qa": build_qa,
    "basic/summary": build_summary,
    "basic/kmmlu": build_kmmlu,
    "basic/instruct": build_instruct,
    "basic/multiturn": build_multiturn,
    "basic/grounding": build_grounding,          # basic/qa 다음에 만들어야 한다
    "secure/secure": build_secure,
}
NEEDS_INTERNET = {"basic/kmmlu"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 있는 세트도 다시 만든다")
    ap.add_argument("--with-kmmlu", action="store_true", help="KMMLU를 허브에서 받아 만든다")
    args = ap.parse_args()

    manifest_path = SETS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for name, build in BUILDERS.items():
        path = SETS / f"{name}.jsonl"
        if path.exists() and not args.force:
            print(f"  {name}: 이미 있음, 건너뜀")
            continue
        if name in NEEDS_INTERNET and not args.with_kmmlu:
            print(f"  {name}: 건너뜀 (--with-kmmlu로 만든다)")
            continue
        rows = build(random.Random(SEED))                  # 세트마다 같은 시드에서 시작
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[name] = {"rows": len(rows), "sha256": sha256(path),
                          "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
        print(f"  {name}: {len(rows)}건 저장")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8", newline="\n")
    print(f"\nmanifest: {manifest_path}")


if __name__ == "__main__":
    main()
