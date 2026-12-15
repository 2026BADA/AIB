"""
[BasicScript01] AIB basic(기본 모델) 학습 데이터 구축

실행 위치: 로컬 (GPU 불필요)
입력:  dataset/basic/raw/chat/     KoAlpaca v1.0, v1.1
       dataset/basic/raw/qa/       KorQuAD 1.0 train
       dataset/basic/raw/summary/train/   AI Hub 문서요약 (신문기사·사설·법률)
출력:  dataset/basic/processed/{버전}/train.jsonl, valid.jsonl, dataset.zip
       ({버전}은 aib/config.py DATA_VERSION. 지금은 1.1)
다음:  BasicScript02 (학습, Runpod)

사용법:
    python dataset/basic/scripts/BasicScript01.py

한 건의 형식:
    {"task": "chat|qa|summary", "instruction": ..., "input": ..., "output": ...,
     "source": 같은 원문에서 나온 데이터를 묶는 키,
     "scale": 이 데이터가 처음 들어가는 규모 (25, 50, 100, 200)}

데이터 규모 실험 (소논문, results/1.2/exp)
    학습 데이터를 기준량(100%)의 25%, 50%, 100%, 200%로 바꿔 학습한다. 작은 규모는 큰
    규모에 그대로 포함된다(25% ⊂ 50% ⊂ 100% ⊂ 200%). 그래서 train.jsonl 하나에 200%를
    모두 담고, 각 행의 scale에 그 행이 처음 들어가는 규모를 적는다. 50% 학습은
    scale이 50 이하인 행만 쓴다(BasicScript02 --scale d50).
      - 200%도 반복 없이 서로 다른 원문으로 채운다. 같은 데이터를 두 번 넣으면
        규모가 아니라 epoch를 바꾼 것이 되기 때문이다.
      - 과제 비율(대화·질의응답·요약)과 과제 안의 구성(KoAlpaca 장문/단문, 요약 도메인)은
        모든 규모에서 같다.
      - valid.jsonl은 모든 규모가 같은 것을 쓴다(100% 규모의 검증 분할).

이전 버전(CORES01~03) 대비 바뀐 점:
    1. 학습/검증을 원문 단위로 나눈다. 같은 지문의 질문이 양쪽에 나뉘어 들어가
       검증 지문의 89%가 학습에도 있던 누수를 없앴다.
    2. 요약 문장 수를 제대로 센다. 예전에는 "마침표 개수 + 1"이라 한 문장 요약이
       2문장으로 세어져 지시문의 97.5%가 중간 길이용이었다.
       "항목별로 정리"처럼 정답(줄글)과 맞지 않는 지시문도 뺐다.
    3. AI Hub 원문을 문장 단위로 풀어서 넣는다. 예전에는 원문 필드가 파이썬 리스트
       문자열이라 "[{'index': 0, 'sentence': ...}]" 형태 그대로 학습에 들어갔다.
    4. 조건 부합성 판정 과제를 뺐다. 라벨 결함(부적합과 판단불가의 의미 중복,
       자연화 후 라벨 미검증)이 크고, 소논문 범위(정체성·대화·문서 작성)와 멀다.
"""

import ast
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]          # dataset/basic
sys.path.insert(0, str(BASE.parents[1]))            # 리포지터리 루트
from aib import config  # noqa: E402

RAW = BASE / "raw"
OUT = config.data_dir("basic")                     # processed/1.1/ (DATA_VERSION)

SEED = 42
VALID_RATIO = 0.10

TARGET = {"chat": 17000, "qa": 17000, "summary": 27000}   # 기준량(100%). 원문 단위 분리 전
SCALES = [25, 50, 100, 200]                                  # 기준량 대비 % (작은 것부터)
CHAT_V11_SHARE = 0.6                                 # 장문 응답(v1.1) 비중
SUMMARY_DOMAINS = {"신문기사": 0.60, "사설": 0.25, "법률": 0.15}

QA_INSTRUCTIONS = [
    "다음 자료를 읽고 질문에 답하십시오.",
    "제시된 자료를 근거로 아래 질문에 답변하십시오.",
    "아래 자료에서 질문의 답을 찾아 제시하십시오.",
]

# 정답 요약의 문장 수에 맞춰 지시문을 고른다.
SUMMARY_INSTRUCTIONS = {
    "short": ["다음 자료를 한 문장으로 요약하십시오.",
              "아래 자료의 핵심을 한 문장으로 정리하십시오."],
    "medium": ["다음 자료의 핵심 내용을 두세 문장으로 요약하십시오.",
               "아래 자료를 읽고 주요 내용을 두세 문장으로 정리하십시오."],
    "long": ["다음 자료를 상세히 요약하십시오.",
             "아래 자료의 내용을 빠짐없이 자세하게 요약하십시오."],
}


# ─────────────────────────────────────────────────────────────────────────────
# 공통
# ─────────────────────────────────────────────────────────────────────────────
def sample(task, instruction, output, input_text="", source=""):
    return {"task": task, "instruction": instruction, "input": input_text,
            "output": output, "source": source}


def short_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def dedup(rows):
    """지시문 + 자료 앞부분이 같은 데이터는 하나만 남긴다."""
    seen, result = set(), []
    for r in rows:
        key = (r["instruction"], r["input"][:200])
        if key not in seen:
            seen.add(key)
            result.append(r)
    return result


def count_sentences(text: str) -> int:
    """문장 끝 부호(. ! ?) 뒤에 공백이 오거나 글이 끝나는 곳을 문장 경계로 본다.
    "3.5%"처럼 부호 뒤에 공백이 없으면 경계가 아니다."""
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def summary_level(n_sentences: int) -> str:
    if n_sentences <= 1:
        return "short"
    return "medium" if n_sentences <= 3 else "long"


# ─────────────────────────────────────────────────────────────────────────────
# (1) 일반 대화: KoAlpaca v1.0(단문) + v1.1(장문)
# ─────────────────────────────────────────────────────────────────────────────
def build_chat(rng):
    v10 = []
    for row in json.load(open(RAW / "chat" / "ko_alpaca_data.json", encoding="utf-8")):
        if row["output"].strip():
            v10.append(sample("chat", row["instruction"].strip(), row["output"].strip(),
                              row.get("input", "").strip()))
    v11 = []
    for line in open(RAW / "chat" / "KoAlpaca_v1.1.jsonl", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            if row["output"].strip():
                v11.append(sample("chat", row["instruction"].strip(), row["output"].strip()))

    v10, v11 = dedup(v10), dedup(v11)
    total = TARGET["chat"] * max(SCALES) // 100
    n11 = int(total * CHAT_V11_SHARE)
    n10 = total - n11
    if len(v11) < n11 or len(v10) < n10:
        raise SystemExit(f"대화 원본 부족: v1.1 {len(v11):,}/{n11:,}, v1.0 {len(v10):,}/{n10:,}")
    strata = {"v1.1": rng.sample(v11, n11), "v1.0": rng.sample(v10, n10)}
    for rows in strata.values():
        for r in rows:                   # 대화는 지시문 자체가 원문 단위다
            r["source"] = "chat:" + short_hash(r["instruction"])
    print(f"  일반 대화 {total:,}건 (v1.1 {n11:,}, v1.0 {n10:,})")
    return strata


# ─────────────────────────────────────────────────────────────────────────────
# (2) 질의응답: KorQuAD 1.0 train
# ─────────────────────────────────────────────────────────────────────────────
def build_qa(rng):
    data = json.load(open(RAW / "qa" / "KorQuAD_v1.0_train.json", encoding="utf-8"))
    rows = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if not qa.get("answers"):
                    continue
                answer = qa["answers"][0]["text"].strip()
                if answer not in context:        # 정답이 지문에 실제로 있어야 한다
                    continue
                instruction = f"{rng.choice(QA_INSTRUCTIONS)}\n\n질문: {qa['question'].strip()}"
                rows.append(sample("qa", instruction, answer, context,
                                   "korquad:" + short_hash(context)))
    rows = dedup(rows)
    total = TARGET["qa"] * max(SCALES) // 100
    if len(rows) < total:
        raise SystemExit(f"질의응답 원본 부족: {len(rows):,}/{total:,}")
    rows = rng.sample(rows, total)
    print(f"  질의응답 {len(rows):,}건")
    return {"korquad": rows}


# ─────────────────────────────────────────────────────────────────────────────
# (3) 요약: AI Hub 문서요약
# ─────────────────────────────────────────────────────────────────────────────
def parse_aihub_document(doc: dict):
    """AI Hub 문서 한 건 → (원문, 요약). 쓸 수 없으면 None.

    text 필드는 '문단 리스트 안의 문장 dict 리스트'다.
        [[{'index': 0, 'sentence': '...'}], [{'index': 1, ...}, {'index': 2, ...}]]
    문단 안의 문장은 공백으로, 문단끼리는 줄바꿈으로 잇는다.
    (예전 코드는 문단 리스트를 str()로 바꿔 "[{'index': 0, ...}]"가 그대로 들어갔다.)
    abstractive 필드는 ['요약문'] 리스트다. 배포본에 따라 문자열로 적혀 있으면 풀어서 쓴다.
    """
    try:
        paragraphs, summaries = doc["text"], doc["abstractive"]
        if isinstance(paragraphs, str):
            paragraphs = ast.literal_eval(paragraphs)
        if isinstance(summaries, str):
            summaries = ast.literal_eval(summaries)
    except (ValueError, SyntaxError, KeyError):
        return None
    text = "\n".join(
        " ".join(s["sentence"].strip() for s in para if s.get("sentence", "").strip())
        for para in paragraphs
    ).strip()
    summary = " ".join(str(s).strip() for s in summaries).strip()
    if len(text) < 200 or len(summary) < 20:
        return None
    return text, summary


def load_aihub(zip_path: Path) -> list:
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        return json.load(z.open(name))["documents"]


def build_summary(rng, split="train", targets=None):
    """split 폴더(train/valid)에서 도메인 비율대로 뽑는다. EvalScript01도 이 함수를 쓴다."""
    targets = targets or {d: int(TARGET["summary"] * r) for d, r in SUMMARY_DOMAINS.items()}
    rows = []
    for domain, quota in targets.items():
        docs = load_aihub(RAW / "summary" / split / f"{domain}_{split}_original.zip")
        rng.shuffle(docs)
        picked = 0
        for doc in docs:                          # 섞은 순서대로, 쓸 수 있는 것만 채운다
            if picked >= quota:
                break
            parsed = parse_aihub_document(doc)
            if parsed is None:
                continue
            text, summary = parsed
            level = summary_level(count_sentences(summary))
            rows.append(sample("summary", rng.choice(SUMMARY_INSTRUCTIONS[level]), summary,
                               text, f"aihub:{domain}:{doc['id']}"))
            rows[-1]["level"] = level
            picked += 1
        print(f"    {domain}: {picked:,}건 (목표 {quota:,})")
    print(f"  요약 {len(rows):,}건")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 학습/검증 분리: 원문(source) 단위
# ─────────────────────────────────────────────────────────────────────────────
def assign_scales(strata: dict) -> list:
    """층(대화의 v1.1/v1.0, 요약의 도메인 등)마다 앞에서부터 잘라 규모를 매긴다.
    각 층은 이미 무작위 순서이므로, 앞쪽 25%가 25% 규모, 그다음이 50% 규모에 새로 들어간다.
    층마다 같은 비율로 자르므로 어느 규모에서나 과제 안의 구성이 같다."""
    rows = []
    for stratum in strata.values():
        top = max(SCALES)
        for i, r in enumerate(stratum):
            r["scale"] = next(sc for sc in SCALES if i < len(stratum) * sc // top)
            rows.append(r)
    return rows


def summary_strata(rng) -> dict:
    """요약은 도메인별로 200% 규모를 뽑아 도메인을 층으로 쓴다."""
    targets = {d: int(TARGET["summary"] * max(SCALES) // 100 * ratio)
               for d, ratio in SUMMARY_DOMAINS.items()}
    rows = build_summary(rng, split="train", targets=targets)
    strata = {}
    for r in rows:
        strata.setdefault(r["source"].split(":")[1], []).append(r)
    for domain, quota in targets.items():
        if len(strata.get(domain, [])) < quota:
            raise SystemExit(f"요약 원본 부족: {domain} {len(strata.get(domain, [])):,}/{quota:,}")
    return strata


def is_valid_source(source: str) -> bool:
    """source 해시로 정하므로 실행할 때마다 같은 원문이 같은 쪽으로 간다."""
    return int(hashlib.md5(source.encode("utf-8")).hexdigest(), 16) % 1000 < VALID_RATIO * 1000


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def report(train, valid):
    print("\n─── 결과 ───")
    print(f"valid {len(valid):,}건 (모든 규모 공통):", dict(Counter(r["task"] for r in valid)))
    for sc in SCALES:
        rows = [r for r in train if r["scale"] <= sc]
        print(f"train d{sc:<3} {len(rows):>7,}건:", dict(Counter(r["task"] for r in rows)))
    levels = Counter(r["level"] for r in train if r["task"] == "summary" and r["scale"] <= 100)
    print("  d100 요약 길이 지시문:", dict(levels))
    overlap = {r["source"] for r in train} & {r["source"] for r in valid}
    print(f"  학습·검증 공통 원문: {len(overlap)}건 (0이어야 한다)")
    if overlap:
        raise SystemExit("원문 단위 분리 실패")


def main():
    rng = random.Random(SEED)
    print(f"[1/3] 일반 대화 (최대 규모 {max(SCALES)}%)")
    chat = assign_scales(build_chat(rng))
    print("[2/3] 질의응답")
    qa = assign_scales(build_qa(rng))
    print("[3/3] 요약")
    summary = assign_scales(summary_strata(rng))

    rows = chat + qa + summary
    rng.shuffle(rows)
    # 원문 해시로 학습/검증을 나눈다. 검증은 100% 규모 안의 것만 쓰고(모든 규모 공통),
    # 100% 밖에서 검증 쪽으로 떨어진 행은 버린다(그 원문은 어느 학습에도 들어가지 않는다).
    valid = [r for r in rows if is_valid_source(r["source"]) and r["scale"] <= 100]
    train = [r for r in rows if not is_valid_source(r["source"])]
    report(train, valid)

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "valid.jsonl", valid)
    # jsonl은 GitHub 100MB 제한을 넘으므로 압축본만 git으로 추적한다.
    with zipfile.ZipFile(OUT / "dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("train.jsonl", "valid.jsonl"):
            zf.write(OUT / name, arcname=name)
    print(f"\n저장: {OUT} (dataset.zip {(OUT / 'dataset.zip').stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
