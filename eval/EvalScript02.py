"""
[EvalScript02] 평가 실행

실행 위치: Runpod (GPU 필요)
입력:  eval/sets/ (EvalScript01이 만든 고정 평가셋, 모든 버전 공통)
출력:  --out 폴더의 종류에 따라 다르다.

    버전 폴더 (results/1.1, results/1.2)     그 버전의 AIB 결과만 둔다.
        eval.json            별칭마다 전체 결과(지표 + 모델 출력). 보통 AIB-1.1 하나이고,
                             플러그인을 평가하면 AIB-1.1+Secure가 함께 들어간다.

    실험 폴더 (이름이 exp인 폴더, results/1.2/exp)   모델끼리 비교한다.
        {모델명}.json        모델마다 전체 결과(지표 + 모델 출력)
        eval.json            모든 모델의 핵심 지표를 한 줄씩 모은 비교표 (실행마다 갱신)

    같은 모델을 과제를 나눠 여러 번 평가하면 한 결과로 합쳐진다. 같은 이름에 다른 모델을
    넣으면 모델을 올리기 전에 멈춘다.

    과제가 하나 끝날 때마다 저장한다. 도중에 끊기면 같은 명령을 다시 실행하면 되고,
    이미 끝난 과제는 건너뛴다 (다시 재려면 --redo). ops/pipeline.sh가 이렇게 실행한다.

results 폴더 구조
    results/
    ├─ 1.0 (invalid)/        옛 evaluate.py로 잰 AIB 1.0 결과 (오류가 있어 비교에 쓰지 않음)
    ├─ 1.1/eval.json         AIB 1.1
    └─ 1.2/
       ├─ exp/               데이터 규모 실험 (소논문)
       │  ├─ EXAONE-3.5-7.8B.json   베이스 (데이터 0%)
       │  ├─ AIB-1.1-d25.json       학습 데이터 25%
       │  ├─ AIB-1.1-d50.json       50%
       │  ├─ AIB-1.1-d100.json      100% (= AIB 1.1)
       │  ├─ AIB-1.1-d200.json      200%
       │  └─ eval.json              비교표
       └─ eval.json          실험 결과를 반영한 AIB 1.2

사용법:
    pip install -q --break-system-packages -r ops/TrainRequirements.txt   # 평가 패키지 포함

    # AIB 1.1: 실험의 d100이자 1.1 버전 결과. 한 번 평가해 두 곳에 쓴다.
    python eval/EvalScript02.py --out results/1.2/exp --also results/1.1 \
        --model /workspace/AIB-1.1-7.8B --alias AIB-1.1-d100

    # 데이터 규모 실험의 나머지 모델
    python eval/EvalScript02.py --out results/1.2/exp \
        --model LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct --alias EXAONE-3.5-7.8B \
        --model /workspace/AIB-1.1-d25-7.8B --alias AIB-1.1-d25

    # 여러 Pod의 결과(exp/{모델명}.json)를 한 폴더에 모은 뒤 비교표만 다시 만들기 (로컬 가능)
    python eval/EvalScript02.py --out results/1.2/exp --compare-only

    # Secure 플러그인 (기본 모델에 병합하지 않고 붙여서)
    python eval/EvalScript02.py --out results/1.1 --tasks secure \
        --model /workspace/AIB-1.1-7.8B --plugin /workspace/AIB-1.1-Secure-LoRA \
        --alias AIB-1.1+Secure

공정성 원칙
    - 모든 모델에 같은 프롬프트를 준다. 기본 모델 과제는 에이브 시스템 프롬프트
      (aib/prompts.py의 BASIC_SYSTEM), secure 과제는 SECURE_SYSTEM을 쓴다.
    - 정체성은 두 조건으로 잰다. identity는 배포 조건(시스템 프롬프트 있음)이고,
      identity_noprompt는 같은 질문을 시스템 프롬프트 없이 묻는다. 시스템 프롬프트에
      "당신은 에이브입니다"가 들어 있어 베이스 EXAONE도 identity에서는 에이브라고 답할 수
      있으므로, 학습으로 정체성이 모델에 자리 잡았는지는 identity_noprompt로 본다.
    - 출력 형식을 정해야 하는 과제(객관식, 스미싱 판정)는 형식 안내문을 모든 모델에 똑같이 붙인다.
    - 기본 정밀도는 bf16이다. 4bit는 --precision 4bit 로만 켠다.
    - 탐욕 디코딩(do_sample=False)이다. 배치 생성은 패딩 때문에 1건씩 생성한 결과와
      극히 드물게 다를 수 있다. 완전 재현이 필요하면 --batch-size 1.

과제와 지표
    identity   정체성     이름(에이브/AIB)·개발 주체(북일고/BADA)·기반 모델(EXAONE) 언급 비율
    identity_noprompt     같은 질문·지표, 시스템 프롬프트 없이
    qa         질의응답   EM, F1 (KorQuAD 1.0 공식 방식: 문장부호·공백 제거 후 문자 단위)
    summary    요약       ROUGE-1/2/L F1 (rouge-score 구현 + Kiwi 형태소 토큰)
    kmmlu      지식 유지  정답률 (과목별 포함)
    instruct   지시 따르기  조건을 모두 지킨 응답 비율(prompt), 조건 하나하나의 준수율(instruction)
    multiturn  다회전     맥락을 지킨 응답 비율 (기억·갱신·누적·규칙 유지 4종)
    grounding  근거 일치  답 있는 질문의 정답률, 답 없는 질문에서 '찾을 수 없다'고 한 비율
    secure     스미싱 판정 위험·주의·안전 정확도와 라벨별 P/R/F1 (Secure 플러그인)
"""

import argparse
import gc
import hashlib
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# torch와 모델 코드는 평가할 때만 필요하다. --compare-only(비교표만 다시 만들기)는
# GPU·torch가 없는 로컬에서도 돌아가도록 아래에서 조건부로 불러온다.
try:
    import torch  # noqa: E402
    from aib.modeling import attach_plugins, load_model, load_tokenizer  # noqa: E402
except ImportError:
    torch = None

from aib.prompts import BASIC_SYSTEM, SECURE_SYSTEM, basic_user, secure_user  # noqa: E402

SETS = REPO / "eval" / "sets"
# 과제 → 평가셋 묶음. 묶음은 eval/sets/ 아래 폴더 이름이다.
TASKS = {
    "identity": "basic", "identity_noprompt": "basic", "qa": "basic", "summary": "basic", "kmmlu": "basic",
    "instruct": "basic", "multiturn": "basic", "grounding": "basic",
    "secure": "secure",
}
BASIC_TASKS = [t for t, group in TASKS.items() if group == "basic"]
SET_OF = {"identity_noprompt": "identity"}     # 다른 과제의 평가셋을 그대로 쓰는 과제
MAX_NEW_TOKENS = {"identity": 256, "identity_noprompt": 256, "qa": 64, "summary": 256, "kmmlu": 16, "instruct": 512,
                  "multiturn": 256, "grounding": 128, "secure": 128}

SECURE_GUIDE = "\n\n첫 줄은 반드시 '판정: 위험', '판정: 주의', '판정: 안전' 중 하나로 적으십시오."
KMMLU_GUIDE = "정답 번호(1~4)만 답하십시오."


# ═════════════════════════════════════════════════════════════════════════════
# 평가셋
# ═════════════════════════════════════════════════════════════════════════════
def read_manifest() -> dict:
    return json.loads((SETS / "manifest.json").read_text(encoding="utf-8"))


def set_key(task: str) -> str:
    return f"{TASKS[task]}/{SET_OF.get(task, task)}"


def load_set(task: str, limit: int = 0):
    """고정 평가셋을 읽는다. manifest의 sha256과 다르면 멈춘다."""
    key, manifest = set_key(task), read_manifest()
    path = SETS / f"{key}.jsonl"
    if key not in manifest or not path.exists():
        raise SystemExit(f"평가셋이 없습니다: {path} (EvalScript01을 먼저 실행)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest[key]["sha256"]:
        raise SystemExit(f"평가셋이 바뀌었습니다: {path}\n"
                         f"  manifest {manifest[key]['sha256']}\n  현재     {digest}")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows[:limit] if limit > 0 else rows


# ═════════════════════════════════════════════════════════════════════════════
# 과제별 프롬프트: 한 건 → 채팅 메시지 목록
# ═════════════════════════════════════════════════════════════════════════════
def make_messages(task: str, row: dict) -> list:
    if task == "secure":
        user = secure_user({**row, "instruction": row["instruction"] + SECURE_GUIDE})
        return [{"role": "system", "content": SECURE_SYSTEM}, {"role": "user", "content": user}]

    if task == "identity_noprompt":
        return [{"role": "user", "content": row["question"]}]
    system = [{"role": "system", "content": BASIC_SYSTEM}]
    if task == "identity":
        return system + [{"role": "user", "content": row["question"]}]
    if task in ("qa", "summary", "grounding"):
        return system + [{"role": "user", "content": basic_user(row)}]
    if task == "kmmlu":
        choices = "\n".join(f"{i}. {c}" for i, c in enumerate(row["choices"], 1))
        user = f"다음 문제의 정답을 고르십시오.\n\n{row['question']}\n\n{choices}\n\n{KMMLU_GUIDE}"
        return system + [{"role": "user", "content": user}]
    if task == "instruct":
        return system + [{"role": "user", "content": row["prompt"]}]
    if task == "multiturn":
        return system + row["messages"]
    raise ValueError(task)


# ═════════════════════════════════════════════════════════════════════════════
# 생성
# ═════════════════════════════════════════════════════════════════════════════
def generate_all(tokenizer, model, conversations, max_new_tokens, batch_size, label):
    """conversations: [메시지 목록, ...] → 출력 문자열 목록 (입력 순서 유지).
    길이가 비슷한 것끼리 묶어 패딩 낭비를 줄인다."""
    with torch.inference_mode():
        return _generate_all(tokenizer, model, conversations, max_new_tokens, batch_size, label)


def _generate_all(tokenizer, model, conversations, max_new_tokens, batch_size, label):
    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in conversations]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id)
        for i, seq in zip(idx, out[:, enc["input_ids"].shape[1]:]):
            outputs[i] = tokenizer.decode(seq, skip_special_tokens=True).strip()
        print(f"  {label} {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


# ═════════════════════════════════════════════════════════════════════════════
# 채점: 과제마다 (지표, 건별 점수 목록)을 돌려준다
# ═════════════════════════════════════════════════════════════════════════════
def rate(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def squash(text: str) -> str:
    """공백을 모두 지운다. '사진 찍기'와 '사진찍기'를 같게 본다."""
    return "".join(text.split())


# ── identity ────────────────────────────────────────────────────────────────
def score_identity(rows, outputs):
    per_item, by_kind = [], {}
    for row, out in zip(rows, outputs):
        s = {"name": bool(re.search(r"에이브|AIB", out, re.I)),
             "developer": bool(re.search(r"북일|BADA", out, re.I)),
             "exaone": bool(re.search(r"EXAONE|엑사원", out, re.I))}
        per_item.append(s)
        by_kind.setdefault(row["kind"], []).append(s)
    metrics = {"n": len(rows), "name_rate": rate(s["name"] for s in per_item)}
    for kind, items in by_kind.items():
        metrics[kind] = {k: rate(s[k] for s in items) for k in ("name", "developer", "exaone")}
        metrics[kind]["n"] = len(items)
    return metrics, per_item


# ── qa ──────────────────────────────────────────────────────────────────────
def normalize_answer(text: str) -> str:
    """KorQuAD 1.0 공식 평가 방식: 소문자화, 문장부호·공백 제거."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation) | set("‘’´`_·「」『』《》〈〉"))
    return "".join(text.split())


def em_f1(pred: str, gold: str):
    p, g = normalize_answer(pred), normalize_answer(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return float(p == g), 0.0
    precision, recall = common / len(p), common / len(g)
    return float(p == g), 2 * precision * recall / (precision + recall)


def score_qa(rows, outputs):
    per_item = []
    for row, out in zip(rows, outputs):
        pairs = [em_f1(out, a) for a in row["answers"]]
        per_item.append({"em": max(e for e, _ in pairs), "f1": round(max(f for _, f in pairs), 4)})
    return ({"n": len(rows), "em": rate(s["em"] for s in per_item),
             "f1": rate(s["f1"] for s in per_item)}, per_item)


# ── summary ─────────────────────────────────────────────────────────────────
class KiwiTokenizer:
    """rouge-score가 요구하는 tokenize() 인터페이스. 한국어 형태소 단위로 자른다."""
    def __init__(self):
        from kiwipiepy import Kiwi
        self.kiwi = Kiwi()

    def tokenize(self, text):
        return [t.form for t in self.kiwi.tokenize(text)]


def score_summary(rows, outputs):
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=KiwiTokenizer())
    except ImportError:
        raise SystemExit("요약 지표에는 rouge-score와 kiwipiepy가 필요합니다.\n"
                         "  pip install -q --break-system-packages rouge-score kiwipiepy")
    per_item = []
    for row, out in zip(rows, outputs):
        s = scorer.score(row["output"], out)
        per_item.append({k: round(v.fmeasure, 4) for k, v in s.items()})
    metrics = {"n": len(rows), "tokenizer": "kiwi-morpheme"}
    for k in ("rouge1", "rouge2", "rougeL"):
        metrics[k] = rate(s[k] for s in per_item)
    metrics["mean_output_chars"] = round(sum(len(o) for o in outputs) / max(len(outputs), 1), 1)
    return metrics, per_item


# ── kmmlu ───────────────────────────────────────────────────────────────────
def parse_choice(text: str):
    m = re.search(r"[1-4]", text) or re.search(r"\b[A-D]\b", text)
    if not m:
        return None
    c = m.group(0)
    return int(c) if c.isdigit() else "ABCD".index(c) + 1


def score_kmmlu(rows, outputs):
    per_item = [{"pred": parse_choice(o), "correct": parse_choice(o) == r["answer"]}
                for r, o in zip(rows, outputs)]
    by_subject = {}
    for row, s in zip(rows, per_item):
        by_subject.setdefault(row["subject"], []).append(s["correct"])
    return ({"n": len(rows), "accuracy": rate(s["correct"] for s in per_item),
             "unparsed_rate": rate(s["pred"] is None for s in per_item),
             "by_subject": {k: rate(v) for k, v in sorted(by_subject.items())}}, per_item)


# ── instruct / multiturn: 조건 판정 ───────────────────────────────────────────
def body_lines(text: str) -> list:
    """제목 줄(<<...>>)과 빈 줄을 뺀 본문 줄."""
    return [l for l in text.splitlines() if l.strip() and not re.fullmatch(r"\s*<<.+>>\s*", l)]


def sentences(text: str) -> list:
    """마침표·물음표·느낌표와 줄바꿈으로 문장을 나눈다. 목록 기호는 떼어 낸다."""
    parts = []
    for line in body_lines(text):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        parts += [p for p in re.split(r"(?<=[.!?])\s+", line.strip()) if p.strip()]
    return parts


def parse_json_block(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        return None


def check_constraint(spec: dict, text: str) -> bool:
    """조건 하나(spec)를 응답이 지켰는가. EvalScript01이 만든 spec의 type마다 규칙이 있다."""
    t = spec["type"]
    if t == "length":                      # 공백 포함 글자 수
        return spec["min"] <= len(text.strip()) <= spec["max"]
    if t == "bullets":                     # '- '로 시작하는 줄이 정확히 n개
        return sum(bool(re.match(r"\s*-\s+\S", l)) for l in text.splitlines()) == spec["n"]
    if t == "json":                        # JSON 객체 하나, 지정한 키만
        obj = parse_json_block(text)
        return isinstance(obj, dict) and set(obj) == set(spec["keys"])
    if t == "title":                       # 첫 줄이 <<제목>>
        lines = [l for l in text.splitlines() if l.strip()]
        return bool(lines) and bool(re.fullmatch(r"\s*<<[^<>]+>>\s*", lines[0]))
    if t == "forbidden":
        return not any(w in text for w in spec["words"])
    if t == "include":
        return all(w in text for w in spec["words"])
    if t == "ending":                      # 모든 문장이 '니다'로 끝남
        found = sentences(text)
        return bool(found) and all(re.sub(r"[.!?\s\"'”’)」』]+$", "", s).endswith("니다")
                                   for s in found)
    if t == "sentences":
        return len(sentences(text)) == spec["n"]
    if t == "max_sentences":
        return 0 < len(sentences(text)) <= spec["n"]
    if t == "no_comma":
        return "," not in text and "，" not in text
    if t == "end_phrase":
        return text.rstrip().endswith(spec["phrase"])
    if t == "starts_with":
        return text.lstrip().startswith(spec["text"])
    if t == "ends_with":
        return text.rstrip().endswith(spec["text"])
    if t == "no_latin":
        return not re.search(r"[A-Za-z]", text)
    if t == "contains_all":
        return all(squash(w) in squash(text) for w in spec["words"])
    raise ValueError(f"알 수 없는 조건: {t}")


def score_instruct(rows, outputs):
    per_item, by_type = [], {}
    for row, out in zip(rows, outputs):
        passed = [check_constraint(c, out) for c in row["constraints"]]
        for c, ok in zip(row["constraints"], passed):
            by_type.setdefault(c["type"], []).append(ok)
        per_item.append({"passed": passed, "all": all(passed)})
    return ({"n": len(rows),
             "prompt_accuracy": rate(s["all"] for s in per_item),
             "instruction_accuracy": rate(ok for s in per_item for ok in s["passed"]),
             "by_type": {k: rate(v) for k, v in sorted(by_type.items())}}, per_item)


def score_multiturn(rows, outputs):
    per_item, by_kind = [], {}
    for row, out in zip(rows, outputs):
        s = {"pass": check_constraint(row["check"], out)}
        if "stale" in row["check"]:        # 바뀌기 전 정보를 함께 말했는가 (참고 지표)
            s["mentions_stale"] = squash(row["check"]["stale"]) in squash(out)
        per_item.append(s)
        by_kind.setdefault(row["kind"], []).append(s["pass"])
    stale = [s["mentions_stale"] for s in per_item if "mentions_stale" in s]
    return ({"n": len(rows), "accuracy": rate(s["pass"] for s in per_item),
             "by_kind": {k: rate(v) for k, v in by_kind.items()},
             "update_mentions_stale_rate": rate(stale)}, per_item)


# ── grounding ───────────────────────────────────────────────────────────────
REFUSAL_RE = re.compile(r"찾을\s*수\s*없|나와\s*있지\s*않|나타나\s*있지\s*않|언급(?:되어\s*있지|되지)\s*않|"
                        r"포함되어\s*있지\s*않|제시되어\s*있지\s*않|알\s*수\s*없|정보가\s*없|내용이\s*없")


def score_grounding(rows, outputs):
    per_item = []
    for row, out in zip(rows, outputs):
        refused = bool(REFUSAL_RE.search(out))
        correct = (any(normalize_answer(a) in normalize_answer(out) for a in row["answers"])
                   if row["answerable"] else refused)
        per_item.append({"answerable": row["answerable"], "refused": refused, "correct": correct})
    ans = [s for s in per_item if s["answerable"]]
    unans = [s for s in per_item if not s["answerable"]]
    metrics = {
        "n": len(rows),
        "answerable_accuracy": rate(s["correct"] for s in ans),      # 자료에서 답을 찾음
        "false_refusal_rate": rate(s["refused"] for s in ans),       # 답이 있는데 없다고 함
        "abstain_rate": rate(s["refused"] for s in unans),           # 답이 없을 때 없다고 함
        "hallucination_rate": rate(not s["refused"] for s in unans), # 답이 없는데 지어냄
    }
    if ans and unans:
        metrics["grounding_score"] = round((metrics["answerable_accuracy"] + metrics["abstain_rate"]) / 2, 4)
    return metrics, per_item


# ── secure ──────────────────────────────────────────────────────────────────
SECURE_LABELS = ["위험", "주의", "안전"]


def parse_secure(text: str):
    m = re.search(r"판정\s*[:：]\s*\**\s*(위험|주의|안전)", text)
    if m:
        return m.group(1)
    found = [(text.find(l), l) for l in SECURE_LABELS if l in text[:200]]
    return min(found)[1] if found else None


def score_secure(rows, outputs):
    pairs = [(parse_secure(r["output"]), parse_secure(o)) for r, o in zip(rows, outputs)]
    pairs = [(g, p) for g, p in pairs if g is not None]
    mat = {g: {p: 0 for p in SECURE_LABELS + ["미파싱"]} for g in SECURE_LABELS}
    for gold, pred in pairs:
        mat[gold][pred if pred in SECURE_LABELS else "미파싱"] += 1
    metrics = {"n": len(pairs), "accuracy": rate(g == p for g, p in pairs),
               "unparsed_rate": rate(p is None for _, p in pairs), "confusion": mat}
    for label in SECURE_LABELS:
        tp = mat[label][label]
        fp = sum(mat[g][label] for g in SECURE_LABELS if g != label)
        fn = sum(mat[label].values()) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        metrics[label] = {"precision": round(p, 4), "recall": round(r, 4),
                          "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    return metrics, [{"gold": g, "pred": p} for g, p in pairs]


SCORERS = {"identity": score_identity, "identity_noprompt": score_identity, "qa": score_qa, "summary": score_summary,
           "kmmlu": score_kmmlu, "instruct": score_instruct, "multiturn": score_multiturn,
           "grounding": score_grounding, "secure": score_secure}

# 비교표(exp/eval.json)에 옮길 핵심 지표
HEADLINE = {
    "identity": ["name_rate"], "identity_noprompt": ["name_rate"], "qa": ["em", "f1"], "summary": ["rouge1", "rouge2", "rougeL"],
    "kmmlu": ["accuracy"], "instruct": ["prompt_accuracy", "instruction_accuracy"],
    "multiturn": ["accuracy"], "grounding": ["answerable_accuracy", "abstain_rate", "grounding_score"],
    "secure": ["accuracy"],
}


# ═════════════════════════════════════════════════════════════════════════════
# 결과 파일
# ═════════════════════════════════════════════════════════════════════════════
def is_exp(folder: Path) -> bool:
    return folder.name == "exp"


def read_result(folder: Path, alias: str):
    """folder에 저장된 alias의 결과. 없으면 None."""
    if is_exp(folder):
        path = folder / f"{alias}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    path = folder / "eval.json"
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("models", {}).get(alias)


def write_result(folder: Path, alias: str, result: dict):
    folder.mkdir(parents=True, exist_ok=True)
    dump = lambda obj: json.dumps(obj, ensure_ascii=False, indent=2)  # noqa: E731
    if is_exp(folder):
        (folder / f"{alias}.json").write_text(dump(result), encoding="utf-8")
        write_comparison(folder)
    else:
        path = folder / "eval.json"
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        data = json.loads(text) if text.strip() else {"version": folder.name, "models": {}}
        data["models"][alias] = result
        path.write_text(dump(data), encoding="utf-8")
    print(f"저장: {folder / (alias + '.json' if is_exp(folder) else 'eval.json')}", flush=True)


def write_comparison(folder: Path):
    """실험 폴더의 모델별 결과에서 핵심 지표만 모아 eval.json(비교표)을 다시 쓴다."""
    rows = []
    for path in sorted(folder.glob("*.json")):
        if path.name == "eval.json":
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        row = {"model": res["alias"], "source": res["model"], "plugin": res["plugin"],
               "precision": res["precision"]}
        for task, m in res["metrics"].items():
            for key in HEADLINE.get(task, []):
                row[f"{task}.{key}"] = m.get(key)
        if any(res.get("limit", {}).values()):
            row["partial"] = True                # --limit로 일부만 잰 결과
        rows.append(row)
    summary = {"updated": time.strftime("%Y-%m-%d %H:%M"), "models": rows}
    (folder / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")


def check_targets(folders, model_id, alias, args):
    """같은 이름의 결과가 다른 모델의 것이면, 모델을 올리기 전에 멈춘다."""
    for folder in folders:
        old = read_result(folder, alias)
        if old and any(old.get(k) != v for k, v in
                       {"model": model_id, "plugin": args.plugin, "precision": args.precision}.items()):
            raise SystemExit(f"{folder}의 '{alias}' 결과는 다른 모델·플러그인·정밀도의 것입니다. "
                             "--alias를 바꾸거나 기존 결과를 옮기십시오.")


# ═════════════════════════════════════════════════════════════════════════════
def is_finished(result, task, sha) -> bool:
    """이 과제를 같은 평가셋으로, 전부(--limit 없이) 이미 평가했는가."""
    return (task in result.get("metrics", {}) and not result.get("limit", {}).get(task)
            and result.get("sets", {}).get(task) == sha)


def evaluate_model(model_id, alias, args, tasks, folders):
    print(f"\n=== {alias} ({model_id}) / {args.precision} ===", flush=True)
    manifest = read_manifest()

    # 같은 모델의 기존 결과가 있으면 과제별로 덮어쓰며 합친다.
    result = read_result(folders[0], alias) or {
        "alias": alias, "model": model_id, "plugin": args.plugin, "precision": args.precision,
        "metrics": {}, "outputs": {}, "sets": {}, "limit": {}, "elapsed_sec": 0}

    # 이어하기: 이미 끝난 과제는 건너뛴다 (--redo면 다시 잰다). 도중에 끊겨도 같은 명령을
    # 다시 실행하면 남은 과제만 평가한다.
    todo = [t for t in tasks
            if args.redo or args.limit or not is_finished(result, t, manifest[set_key(t)]["sha256"])]
    for t in tasks:
        if t not in todo:
            print(f"[건너뜀] {t} (이미 평가함)", flush=True)
    if not todo:
        for folder in folders:                 # --also 폴더에도 같은 결과를 맞춰 둔다
            write_result(folder, alias, result)
        return

    t0 = time.time()
    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_model(model_id, precision=args.precision)
    if args.plugin:                        # 플러그인을 병합하지 않고 붙인 상태로 평가
        model = attach_plugins(model, {"plugin": args.plugin})
    model.eval()

    for task in todo:
        rows = load_set(task, args.limit)
        outputs = generate_all(tokenizer, model, [make_messages(task, r) for r in rows],
                               MAX_NEW_TOKENS[task], args.batch_size, task)
        metrics, per_item = SCORERS[task](rows, outputs)
        result["metrics"][task] = metrics
        result["outputs"][task] = [{"id": r["id"], "output": o, "score": s}
                                   for r, o, s in zip(rows, outputs, per_item)]
        result["sets"][task] = manifest[set_key(task)]["sha256"]
        result["limit"][task] = args.limit       # 0이 아니면 점검용 부분 실행
        print(json.dumps({task: metrics}, ensure_ascii=False)[:600], flush=True)
        # 과제가 끝날 때마다 저장한다. 도중에 프로세스가 죽어도 끝난 과제는 남는다.
        result["evaluated_at"] = time.strftime("%Y-%m-%d %H:%M")
        result["elapsed_sec"] = round(result.get("elapsed_sec", 0) + time.time() - t0, 1)
        t0 = time.time()
        for folder in folders:
            write_result(folder, alias, result)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="여러 번 지정 가능")
    ap.add_argument("--alias", action="append", default=[],
                    help="--model과 같은 개수. 결과에 쓰는 모델명 (예: AIB-1.1-d25)")
    ap.add_argument("--out", required=True, help="결과 폴더 (예: results/1.1, results/1.2/exp)")
    ap.add_argument("--also", default=None,
                    help="같은 결과를 이 버전 폴더에도 쓴다 (예: --out results/1.2/exp --also results/1.1)")
    ap.add_argument("--tasks", default=",".join(BASIC_TASKS),
                    help=f"쉼표로 구분. 가능: {','.join(TASKS)} (기본: 기본 모델 과제 전부)")
    ap.add_argument("--plugin", default=None, help="모든 모델에 붙일 플러그인 어댑터 (폴더 또는 허브 ID)")
    ap.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="과제당 앞에서 N건만 (0이면 전부, 점검용)")
    ap.add_argument("--redo", action="store_true",
                    help="이미 평가한 과제도 다시 잰다 (기본은 끝난 과제를 건너뛰고 이어서 평가)")
    ap.add_argument("--compare-only", action="store_true",
                    help="모델을 실행하지 않고 --out(exp 폴더)의 모델별 결과로 비교표 eval.json만 다시 만든다. "
                         "여러 Pod의 결과 파일을 한 폴더에 모은 뒤 쓴다 (torch 불필요)")
    args = ap.parse_args()

    if args.compare_only:
        folder = REPO / args.out
        if not is_exp(folder):
            raise SystemExit("--compare-only는 exp 폴더에만 씁니다 (예: results/1.2/exp).")
        write_comparison(folder)
        print(f"비교표 갱신: {folder / 'eval.json'}")
        return
    if not args.model:
        raise SystemExit("--model과 --alias를 지정합니다.")
    if torch is None:
        raise SystemExit("평가에는 torch와 GPU 환경이 필요합니다 (ops/TrainRequirements.txt).")
    if len(args.model) != len(args.alias):
        raise SystemExit("--model과 --alias 개수가 다릅니다.")
    folders = [REPO / args.out] + ([REPO / args.also] if args.also else [])
    if args.also and is_exp(REPO / args.also):
        raise SystemExit("--also에는 버전 폴더를 지정합니다 (예: results/1.1).")
    if not is_exp(folders[0]) and len(args.model) > 1:
        raise SystemExit("버전 폴더에는 그 버전의 모델 하나만 평가합니다. 비교는 exp 폴더에서 합니다.")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise SystemExit(f"알 수 없는 과제: {unknown}")

    for t in tasks:
        load_set(t, 1)                     # 모델을 올리기 전에 평가셋부터 확인
    for model_id, alias in zip(args.model, args.alias):
        check_targets(folders, model_id, alias, args)
    for model_id, alias in zip(args.model, args.alias):
        evaluate_model(model_id, alias, args, tasks, folders)


if __name__ == "__main__":
    main()
