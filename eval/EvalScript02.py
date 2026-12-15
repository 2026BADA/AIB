"""
[EvalScript02] 평가 실행

실행 위치: Runpod (GPU 필요)
입력:  eval/sets/*.jsonl (EvalScript01이 만든 고정 평가셋)
출력:  results/{버전}/{별칭}__{시스템}.json              지표
       results/{버전}/{별칭}__{시스템}.predictions.jsonl 모델 출력 전체 (사람이 다시 볼 수 있게)
       {버전}은 평가 코드의 버전(aib/config.py의 AIB_VERSION, 지금은 1.1)이다. 같은 평가 코드로
       잰 결과(AIB 1.0, EXAONE 대조군 포함)는 모두 이 폴더에 모은다. 옛 평가 코드의 결과는
       results/1.0 (legacy)/에 있다.

사용법:
    pip install -q --break-system-packages rouge-score kiwipiepy   # 요약 지표용

    # AIB 1.1 기본 모델 (학습 조건 = 에이브 시스템 프롬프트)
    python eval/EvalScript02.py --model /workspace/AIB-1.1-7.8B --alias AIB-1.1 --system aib

    # 기존 AIB 1.0(구 AIB-Core)과 EXAONE 베이스를 같은 조건으로
    python eval/EvalScript02.py --system legacy \
        --model BADA-AI/AIB-1.0-7.8B --alias AIB-1.0 \
        --model LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct --alias EXAONE

    # 플러그인을 붙여서 (기본 모델 + 세큐어 플러그인)
    python eval/EvalScript02.py --tasks secure --model /workspace/AIB-1.1-7.8B \
        --plugin /workspace/AIB-1.1-Secure-LoRA --alias AIB-1.1+Secure

    # 시스템 프롬프트 유무에 따른 정체성 응답 비교
    python eval/EvalScript02.py --tasks identity --system none --model ... --alias ...

--system (기본 모델 과제에 넣는 시스템 프롬프트, aib/prompts.py)
    aib     에이브 시스템 프롬프트 (새 학습 조건)
    legacy  "You are EXAONE model ..." (AIB 1.0(구 AIB-Core) 학습 조건, EXAONE 기본값)
    none    시스템 프롬프트 없음
    secure 과제는 언제나 세큐어 학습 조건(SECURE_SYSTEM)으로 묻는다. none이면 없이 묻는다.

공정성 원칙
    - 모든 모델에 같은 프롬프트를 준다. 출력 형식을 정해야 하는 과제(판정, 객관식)는
      형식 안내문을 모든 모델에 똑같이 붙인다.
    - 기본 정밀도는 bf16이다. 4bit는 --precision 4bit 로만 켠다.
    - 탐욕 디코딩(do_sample=False)이다. 배치 생성은 패딩 때문에 1건씩 생성한 결과와
      극히 드물게 다를 수 있다. 완전 재현이 필요하면 --batch-size 1.

지표
    identity   이름(에이브/AIB)·개발 주체(북일고/BADA)·기반 모델(EXAONE) 언급 비율
    qa         EM, F1 (KorQuAD 1.0 공식 방식: 문장부호·공백 제거 후 문자 단위)
    summary    ROUGE-1/2/L F1 (rouge-score 구현 + Kiwi 형태소 토큰)
    kmmlu      정답률
    judgment_legacy  종합 판정 4종 정확도, 조건별 3종 정확도, 판단불가→부적합 오분류율
                     (학습에서 본 지문 / 처음 보는 지문을 나눠서도 집계)
    secure     위험·주의·안전 정확도와 라벨별 P/R/F1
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

import torch  # noqa: E402

from aib.config import AIB_VERSION  # noqa: E402
from aib.modeling import attach_plugins, load_model, load_tokenizer  # noqa: E402
from aib.prompts import (SECURE_SYSTEM, SYSTEM_PROMPTS, basic_user,  # noqa: E402
                         build_messages, secure_user)

SETS = REPO / "eval" / "sets"
ALL_TASKS = ["identity", "qa", "summary", "kmmlu", "judgment_legacy", "secure"]
MAX_NEW_TOKENS = {"identity": 256, "qa": 64, "summary": 256, "kmmlu": 16,
                  "judgment_legacy": 512, "secure": 128}

JUDGE_GUIDE = (
    "\n\n각 조건마다 '조건 번호.' 다음 줄에 '→ 적합', '→ 부적합', '→ 판단불가' 중 하나를 적고, "
    "마지막 줄에 '종합 판정: 전체 적합', '종합 판정: 부분 적합', '종합 판정: 부적합', "
    "'종합 판정: 판정 불완전' 중 하나를 적으십시오."
)
SECURE_GUIDE = "\n\n첫 줄은 반드시 '판정: 위험', '판정: 주의', '판정: 안전' 중 하나로 적으십시오."


# ═════════════════════════════════════════════════════════════════════════════
# 평가셋
# ═════════════════════════════════════════════════════════════════════════════
def load_set(name: str, limit: int):
    """고정 평가셋을 읽는다. manifest의 sha256과 다르면 멈춘다."""
    path = SETS / f"{name}.jsonl"
    manifest = json.loads((SETS / "manifest.json").read_text(encoding="utf-8"))
    if name not in manifest or not path.exists():
        raise SystemExit(f"평가셋이 없습니다: {path} (EvalScript01을 먼저 실행)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest[name]["sha256"]:
        raise SystemExit(f"평가셋이 바뀌었습니다: {path}\n  manifest {manifest[name]['sha256']}\n  현재     {digest}")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows[:limit] if limit > 0 else rows


# ═════════════════════════════════════════════════════════════════════════════
# 과제별 프롬프트: 한 건 → (시스템, 사용자 발화)
# ═════════════════════════════════════════════════════════════════════════════
def make_prompt(task: str, row: dict, system):
    if task == "identity":
        return system, row["question"]
    if task in ("qa", "summary"):
        return system, basic_user(row)
    if task == "kmmlu":
        choices = "\n".join(f"{i}. {c}" for i, c in enumerate(row["choices"], 1))
        return system, (f"다음 문제의 정답을 고르십시오.\n\n{row['question']}\n\n{choices}\n\n"
                        "정답 번호(1~4)만 답하십시오.")
    if task == "judgment_legacy":
        return system, row["instruction"] + JUDGE_GUIDE + "\n\n" + row["input"]
    if task == "secure":
        sys_prompt = SECURE_SYSTEM if system is not None else None
        return sys_prompt, secure_user({**row, "instruction": row["instruction"] + SECURE_GUIDE})
    raise ValueError(task)


# ═════════════════════════════════════════════════════════════════════════════
# 생성
# ═════════════════════════════════════════════════════════════════════════════
@torch.inference_mode()
def generate_all(tokenizer, model, prompts, max_new_tokens, batch_size, label):
    """prompts: [(system, user), ...] → 출력 문자열 목록 (입력 순서 유지).
    길이가 비슷한 것끼리 묶어 패딩 낭비를 줄인다."""
    texts = [tokenizer.apply_chat_template(build_messages(s, u), tokenize=False,
                                           add_generation_prompt=True) for s, u in prompts]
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
# 채점
# ═════════════════════════════════════════════════════════════════════════════
def rate(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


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
        per_item.append({"em": max(e for e, _ in pairs), "f1": max(f for _, f in pairs)})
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
    return ({"n": len(rows), "accuracy": rate(s["correct"] for s in per_item),
             "unparsed_rate": rate(s["pred"] is None for s in per_item)}, per_item)


# ── judgment_legacy ─────────────────────────────────────────────────────────
OVERALL_LABELS = ["전체 적합", "부분 적합", "부적합", "판정 불완전"]
CONDITION_LABELS = ["적합", "부적합", "판단불가"]
OVERALL_RE = re.compile(r"종합\s*판정\s*[:：]?\s*\**\s*(전체\s*적합|부분\s*적합|판정\s*불완전|부적합)")
# "조건 1. ...\n→ 적합"(학습 형식)과 "조건 1. ... → 적합"(한 줄) 모두 받는다.
CONDITION_RE = re.compile(r"조건\s*(\d+)\s*\.[^\n→]*\n?\s*→\s*(판단불가|부적합|적합)")


def parse_overall(text: str):
    m = OVERALL_RE.search(text)
    return re.sub(r"\s+", " ", m.group(1)) if m else None


def parse_conditions(text: str) -> dict:
    """{조건 번호: 판정}. 같은 번호가 여러 번 나오면 첫 판정을 쓴다."""
    result = {}
    for num, label in CONDITION_RE.findall(text):
        result.setdefault(int(num), label)
    return result


def confusion(pairs, labels):
    mat = {g: {p: 0 for p in labels + ["미파싱"]} for g in labels}
    for gold, pred in pairs:
        mat[gold][pred if pred in labels else "미파싱"] += 1
    return mat


def judgment_metrics(items):
    overall = [(i["gold_overall"], i["pred_overall"]) for i in items]
    conditions = [pair for i in items for pair in i["condition_pairs"]]
    cond_mat = confusion(conditions, CONDITION_LABELS)
    n_unknown = sum(cond_mat["판단불가"].values())
    return {
        "n": len(items),
        "overall_accuracy": rate(g == p for g, p in overall),
        "overall_confusion": confusion(overall, OVERALL_LABELS),
        "n_conditions": len(conditions),
        "condition_accuracy": rate(g == p for g, p in conditions),
        "condition_confusion": cond_mat,
        "unknown_as_unfit_rate": round(cond_mat["판단불가"]["부적합"] / n_unknown, 4) if n_unknown else None,
    }


def score_judgment(rows, outputs):
    per_item = []
    for row, out in zip(rows, outputs):
        gold, pred = parse_conditions(row["output"]), parse_conditions(out)
        per_item.append({
            "seen": row["seen_in_legacy_train"],
            "gold_overall": parse_overall(row["output"]),
            "pred_overall": parse_overall(out),
            "condition_pairs": [(g, pred.get(k)) for k, g in sorted(gold.items())],
        })
    return ({"all": judgment_metrics(per_item),
             "seen_in_train": judgment_metrics([i for i in per_item if i["seen"]]),
             "unseen": judgment_metrics([i for i in per_item if not i["seen"]])}, per_item)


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
    mat = confusion(pairs, SECURE_LABELS)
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


SCORERS = {"identity": score_identity, "qa": score_qa, "summary": score_summary,
           "kmmlu": score_kmmlu, "judgment_legacy": score_judgment, "secure": score_secure}


# ═════════════════════════════════════════════════════════════════════════════
def evaluate_model(model_id, alias, args, tasks):
    print(f"\n=== {alias} ({model_id}) / system={args.system} / {args.precision} ===", flush=True)
    t0 = time.time()
    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_model(model_id, precision=args.precision)
    if args.plugin:                        # 플러그인을 병합하지 않고 붙인 상태로 평가
        model = attach_plugins(model, {"plugin": args.plugin})
    model.eval()
    system = SYSTEM_PROMPTS[args.system]
    manifest = json.loads((SETS / "manifest.json").read_text(encoding="utf-8"))

    result = {"model": model_id, "plugin": args.plugin, "alias": alias, "system": args.system,
              "precision": args.precision, "metrics": {},
              "sets": {t: manifest[t]["sha256"] for t in tasks}}
    out_dir = REPO / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{alias}__{args.system}"

    with open(out_dir / f"{stem}.predictions.jsonl", "w", encoding="utf-8") as pred_file:
        for task in tasks:
            rows = load_set(task, args.limit)
            prompts = [make_prompt(task, r, system) for r in rows]
            outputs = generate_all(tokenizer, model, prompts, MAX_NEW_TOKENS[task],
                                   args.batch_size, task)
            metrics, per_item = SCORERS[task](rows, outputs)
            result["metrics"][task] = metrics
            print(json.dumps({task: metrics}, ensure_ascii=False)[:600], flush=True)
            for row, out, score in zip(rows, outputs, per_item):
                pred_file.write(json.dumps({"task": task, "id": row["id"], "output": out,
                                            "score": score}, ensure_ascii=False) + "\n")

    result["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"저장: {out_dir / stem}.json", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="여러 번 지정 가능")
    ap.add_argument("--alias", action="append", required=True, help="--model과 같은 개수")
    ap.add_argument("--system", choices=list(SYSTEM_PROMPTS), default="aib")
    ap.add_argument("--tasks", default=None,
                    help=f"쉼표로 구분. 가능: {','.join(ALL_TASKS)}. "
                         "생략하면 identity,qa,summary,kmmlu 중 만들어 둔 세트")
    ap.add_argument("--plugin", default=None,
                    help="모든 모델에 붙일 플러그인 어댑터 (폴더 또는 허브 ID)")
    ap.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="과제당 앞에서 N건만 (0이면 전부, 점검용)")
    ap.add_argument("--out", default=f"results/{AIB_VERSION}")
    args = ap.parse_args()

    if len(args.model) != len(args.alias):
        raise SystemExit("--model과 --alias 개수가 다릅니다.")
    if args.tasks is None:
        manifest = json.loads((SETS / "manifest.json").read_text(encoding="utf-8"))
        tasks = [t for t in ["identity", "qa", "summary", "kmmlu"] if t in manifest]
        if "kmmlu" not in tasks:
            print("참고: kmmlu 평가셋이 없어 건너뜁니다 (EvalScript01 --with-kmmlu로 만든다).", flush=True)
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = set(tasks) - set(ALL_TASKS)
    if unknown:
        raise SystemExit(f"알 수 없는 과제: {unknown}")
    for t in tasks:
        load_set(t, 1)                     # 모델을 올리기 전에 평가셋부터 확인

    for model_id, alias in zip(args.model, args.alias):
        evaluate_model(model_id, alias, args, tasks)


if __name__ == "__main__":
    main()
