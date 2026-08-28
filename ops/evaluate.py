#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ops/evaluate.py -- 에이브 정량 평가 스크립트 (대조군 동일 조건 비교)

역할
    dataset/security/processed/test.jsonl 로 위험/주의/안전 3분류 성능을 측정하고,
    dataset/core/processed/valid.jsonl 로 요약 ROUGE, 질의응답 EM/F1,
    조건 부합성 판정 정확도를 측정한다. 대조군 모델을 함께 지정하면
    동일 프롬프트·동일 표본으로 순차 평가하여 하나의 JSON에 모은다.

입력
    dataset/security/processed/test.jsonl   (instruction / input / output)
    dataset/core/processed/valid.jsonl      (instruction / input / output)

출력
    results/eval_<모델별칭>.json            모델별 원본 결과
    results/summary.json                    전 모델 통합 (발표 자료 그래프 입력)

이전 단계  SECUS05 (세큐리티 병합 완료)
다음 단계  없음. summary.json 을 그대로 전달하면 된다.

실행 예
    # 리포지터리 루트에서 실행하는 것을 권장하나, 어느 위치에서 실행해도 동작한다.
    python ops/evaluate.py --model /workspace/AIB-Security-7.8B --alias AIB-Security --task security

    # 대조군까지 한 번에 (권장, 순차 로드)
    python ops/evaluate.py --task all \
        --model /workspace/AIB-Core-7.8B          --alias AIB-Core \
        --model /workspace/AIB-Security-7.8B      --alias AIB-Security \
        --model LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct --alias EXAONE-3.5-7.8B \
        --model Qwen/Qwen2.5-7B-Instruct          --alias Qwen2.5-7B \
        --model meta-llama/Llama-3.1-8B-Instruct  --alias Llama-3.1-8B

주의
    - EXAONE 계열은 revision 고정이 필요하다. --exaone-revision 기본값이 적용된다.
    - 4bit 로드가 기본이다. VRAM 여유가 있으면 --dtype bf16 으로 정확도를 높인다.
    - 표본 수는 --n-security / --n-core 로 제한한다. 전량 평가는 -1.
    - 모델을 하나 끝낼 때마다 GPU 메모리를 비우고 다음 모델을 올린다.
    - 기본 경로는 이 파일의 상위 디렉터리(리포지터리 루트)를 기준으로 잡히므로
      작업 디렉터리가 어디든 동일하게 동작한다. --security-test 등에 절대 경로나
      상대 경로를 직접 주면 그 값이 우선한다.
"""

import argparse
import gc
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

EXAONE_COMMIT = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

# 이 파일이 ops/ 안에 있다고 보고 상위 디렉터리를 리포지터리 루트로 삼는다.
# 루트에 바로 두었다면 REPO_ROOT 를 Path(__file__).resolve().parent 로 바꾸면 된다.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SECURITY_TEST = REPO_ROOT / "dataset" / "security" / "processed" / "test.jsonl"
DEFAULT_CORE_VALID = REPO_ROOT / "dataset" / "core" / "processed" / "valid.jsonl"
DEFAULT_OUT = REPO_ROOT / "results"


def resolve(p):
    """사용자가 준 경로는 현재 작업 디렉터리 기준, 기본값은 리포지터리 루트 기준."""
    p = Path(p)
    return p if p.is_absolute() else p.resolve()

# ----------------------------------------------------------------------------
# 프롬프트 : 대조군도 같은 형식을 받도록 고정한다.
# 에이브는 학습 형식이 이미 같으므로 추가 지시가 필요 없고,
# 대조군은 출력 라벨을 강제해야 파싱이 가능하다.
# ----------------------------------------------------------------------------
SEC_SYSTEM = "당신은 한국어 문자 메시지 보안 분석 도우미입니다."
SEC_GUIDE = (
    "\n\n첫 줄은 반드시 다음 형식으로만 답하세요.\n"
    "판정: 위험\n또는\n판정: 주의\n또는\n판정: 안전"
)
CORE_JUDGE_GUIDE = (
    "\n\n각 조건에 대해 적합 / 부적합 / 판단불가 중 하나로 판정하고, "
    "마지막 줄에 종합 판정을 적으세요."
)

SEC_LABELS = ["위험", "주의", "안전"]
JUDGE_LABELS = ["적합", "부적합", "판단불가"]


def parse_label(text, labels):
    """출력에서 판정 라벨을 뽑는다. 형식이 어긋난 대조군도 잡히도록 완화 파싱."""
    m = re.search(r"판정\s*[:：]\s*(" + "|".join(labels) + r")", text)
    if m:
        return m.group(1)
    # 판단불가를 부적합보다 먼저 찾아야 부분 일치 오류가 없다
    for lab in sorted(labels, key=len, reverse=True):
        if lab in text[:200]:
            return lab
    return None


# ----------------------------------------------------------------------------
# 지표
# ----------------------------------------------------------------------------
def confusion(gold, pred, labels):
    mat = {g: {p: 0 for p in labels + ["미파싱"]} for g in labels}
    for g, p in zip(gold, pred):
        if g not in mat:
            continue
        mat[g][p if p in labels else "미파싱"] += 1
    return mat


def prf(mat, labels, positive):
    """positive 라벨 기준 precision / recall / f1."""
    tp = mat[positive][positive]
    fn = sum(v for k, v in mat[positive].items() if k != positive)
    fp = sum(mat[g][positive] for g in labels if g != positive)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def char_tokens(s):
    """한국어는 어절 단위가 거칠어 문자 bigram 을 기본 단위로 쓴다."""
    s = re.sub(r"\s+", "", s)
    return [s[i:i + 2] for i in range(len(s) - 1)] if len(s) > 1 else list(s)


def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, dp[j] = dp[j], prev + 1 if x == y else max(dp[j], dp[j - 1])
    return dp[-1]


def rouge(pred, gold):
    """ROUGE-1 / 2 / L (F1). 문자 단위 + 문자 bigram 기준."""
    p1, g1 = list(re.sub(r"\s+", "", pred)), list(re.sub(r"\s+", "", gold))
    p2, g2 = char_tokens(pred), char_tokens(gold)

    def f1(pt, gt):
        if not pt or not gt:
            return 0.0
        common = sum((Counter(pt) & Counter(gt)).values())
        pr, rc = common / len(pt), common / len(gt)
        return 2 * pr * rc / (pr + rc) if pr + rc else 0.0

    l = lcs_len(p1, g1)
    if p1 and g1 and l:
        pr, rc = l / len(p1), l / len(g1)
        rl = 2 * pr * rc / (pr + rc)
    else:
        rl = 0.0
    return f1(p1, g1), f1(p2, g2), rl


def norm_answer(s):
    s = re.sub(r"[^\w가-힣]", "", s)
    return s.strip().lower()


def em_f1(pred, gold):
    p, g = norm_answer(pred), norm_answer(gold)
    em = 1.0 if p == g else 0.0
    pt, gt = list(p), list(g)
    if not pt or not gt:
        return em, 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if not common:
        return em, 0.0
    pr, rc = common / len(pt), common / len(gt)
    return em, 2 * pr * rc / (pr + rc)


# ----------------------------------------------------------------------------
# 데이터 적재
# ----------------------------------------------------------------------------
def load_jsonl(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def classify_core(row):
    """코어 valid 샘플을 요약 / 질의응답 / 판정 / 대화 중 하나로 분류."""
    ins, out = row.get("instruction", ""), row.get("output", "")
    if any(k in out for k in JUDGE_LABELS) and "조건" in ins + out:
        return "judge"
    if "요약" in ins:
        return "summary"
    if row.get("input") and len(row.get("input", "")) > 60:
        return "qa"
    return "chat"


# ----------------------------------------------------------------------------
# 추론
# ----------------------------------------------------------------------------
def load_model(model_id, dtype, revision):
    tk = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, revision=revision)
    if tk.pad_token is None:
        tk.pad_token = tk.eos_token
    kw = dict(trust_remote_code=True, device_map="auto", revision=revision)
    if dtype == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["torch_dtype"] = torch.bfloat16
    else:
        kw["torch_dtype"] = torch.bfloat16
    md = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    md.eval()
    return tk, md


@torch.inference_mode()
def generate(tk, md, msgs, max_new_tokens):
    prompt = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tk(prompt, return_tensors="pt", truncation=True, max_length=3072).to(md.device)
    out = md.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                      temperature=None, top_p=None, pad_token_id=tk.pad_token_id)
    return tk.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------
# 평가 루틴
# ----------------------------------------------------------------------------
def eval_security(tk, md, rows, is_aib, log_every):
    gold, pred, unparsed = [], [], 0
    for i, r in enumerate(rows, 1):
        instruction = r["instruction"] + ("" if is_aib else SEC_GUIDE)
        user = f"{instruction}\n\n문자 메시지:\n{r['input']}"
        msgs = [{"role": "system", "content": SEC_SYSTEM}, {"role": "user", "content": user}]
        txt = generate(tk, md, msgs, 96)
        g = parse_label(r["output"], SEC_LABELS)
        p = parse_label(txt, SEC_LABELS)
        if g is None:
            continue
        if p is None:
            unparsed += 1
        gold.append(g)
        pred.append(p)
        if log_every and i % log_every == 0:
            print(f"  security {i}/{len(rows)}", flush=True)

    mat = confusion(gold, pred, SEC_LABELS)
    acc = sum(mat[l][l] for l in SEC_LABELS) / len(gold) if gold else 0.0
    return {
        "n": len(gold),
        "accuracy": round(acc, 4),
        "confusion_matrix": mat,
        "danger": prf(mat, SEC_LABELS, "위험"),
        "caution": prf(mat, SEC_LABELS, "주의"),
        "safe": prf(mat, SEC_LABELS, "안전"),
        "format_violation_rate": round(unparsed / len(gold), 4) if gold else 0.0,
    }


def eval_core(tk, md, rows, is_aib, log_every):
    buckets = defaultdict(list)
    for r in rows:
        buckets[classify_core(r)].append(r)

    res = {}

    # 요약
    r1 = r2 = rl = 0.0
    sm = buckets["summary"]
    for i, r in enumerate(sm, 1):
        user = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
        txt = generate(tk, md, [{"role": "user", "content": user}], 512)
        a, b, c = rouge(txt, r["output"])
        r1, r2, rl = r1 + a, r2 + b, rl + c
        if log_every and i % log_every == 0:
            print(f"  summary {i}/{len(sm)}", flush=True)
    n = max(len(sm), 1)
    res["summary"] = {"n": len(sm), "rouge_1": round(r1 / n, 4),
                      "rouge_2": round(r2 / n, 4), "rouge_l": round(rl / n, 4)}

    # 질의응답
    em = f1 = 0.0
    qa = buckets["qa"]
    for i, r in enumerate(qa, 1):
        user = f"{r['instruction']}\n\n{r.get('input','')}"
        txt = generate(tk, md, [{"role": "user", "content": user}], 128)
        e, f = em_f1(txt, r["output"])
        em, f1 = em + e, f1 + f
        if log_every and i % log_every == 0:
            print(f"  qa {i}/{len(qa)}", flush=True)
    n = max(len(qa), 1)
    res["qa"] = {"n": len(qa), "em": round(em / n, 4), "f1": round(f1 / n, 4)}

    # 조건 부합성 판정
    gold, pred = [], []
    jd = buckets["judge"]
    for i, r in enumerate(jd, 1):
        instruction = r["instruction"] + ("" if is_aib else CORE_JUDGE_GUIDE)
        user = f"{instruction}\n\n{r.get('input','')}"
        txt = generate(tk, md, [{"role": "user", "content": user}], 512)
        g = parse_label(r["output"].split("종합 판정")[-1], JUDGE_LABELS) \
            or parse_label(r["output"], JUDGE_LABELS)
        p = parse_label(txt.split("종합 판정")[-1], JUDGE_LABELS) \
            or parse_label(txt, JUDGE_LABELS)
        if g is None:
            continue
        gold.append(g)
        pred.append(p)
        if log_every and i % log_every == 0:
            print(f"  judge {i}/{len(jd)}", flush=True)
    mat = confusion(gold, pred, JUDGE_LABELS)
    acc = sum(mat[l][l] for l in JUDGE_LABELS) / len(gold) if gold else 0.0
    unk_as_fail = mat["판단불가"]["부적합"]
    res["judge"] = {
        "n": len(gold),
        "accuracy": round(acc, 4),
        "confusion_matrix": mat,
        "unknown_as_unfit": unk_as_fail,
        "unknown_as_unfit_rate": round(unk_as_fail / max(sum(mat["판단불가"].values()), 1), 4),
    }
    return res


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="반복 지정 가능")
    ap.add_argument("--alias", action="append", required=True, help="--model 과 같은 개수")
    ap.add_argument("--task", choices=["security", "core", "all"], default="all")
    ap.add_argument("--security-test", default=str(DEFAULT_SECURITY_TEST))
    ap.add_argument("--core-valid", default=str(DEFAULT_CORE_VALID))
    ap.add_argument("--n-security", type=int, default=1000, help="-1 이면 전량")
    ap.add_argument("--n-core", type=int, default=600, help="-1 이면 전량")
    ap.add_argument("--dtype", choices=["4bit", "bf16"], default="4bit")
    ap.add_argument("--exaone-revision", default=EXAONE_COMMIT)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args()

    if len(a.model) != len(a.alias):
        raise SystemExit("--model 과 --alias 개수가 다릅니다.")

    out_dir = resolve(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sec_path, core_path = resolve(a.security_test), resolve(a.core_valid)

    for label, path, needed in (("security test", sec_path, a.task in ("security", "all")),
                                ("core valid", core_path, a.task in ("core", "all"))):
        if needed and not path.exists():
            raise SystemExit(f"{label} 파일을 찾지 못했습니다: {path}")

    sec_rows = load_jsonl(sec_path, a.n_security) if a.task in ("security", "all") else []
    core_rows = load_jsonl(core_path, a.n_core) if a.task in ("core", "all") else []
    print(f"리포지터리 루트: {REPO_ROOT}", flush=True)
    print(f"표본: security {len(sec_rows)}건 / core {len(core_rows)}건", flush=True)

    summary = {"config": {"dtype": a.dtype, "n_security": len(sec_rows),
                          "n_core": len(core_rows), "task": a.task}, "models": {}}

    for model_id, alias in zip(a.model, a.alias):
        print(f"\n=== {alias} ({model_id}) ===", flush=True)
        rev = a.exaone_revision if "EXAONE" in model_id and model_id.startswith("LGAI") else None
        is_aib = "AIB" in model_id.upper() or "AIB" in alias.upper()
        t0 = time.time()
        tk, md = load_model(model_id, a.dtype, rev)

        entry = {"model_id": model_id, "is_aib": is_aib}
        if sec_rows:
            entry["security"] = eval_security(tk, md, sec_rows, is_aib, a.log_every)
        if core_rows:
            entry["core"] = eval_core(tk, md, core_rows, is_aib, a.log_every)
        entry["elapsed_sec"] = round(time.time() - t0, 1)

        with open(out_dir / f"eval_{alias}.json", "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
        summary["models"][alias] = entry
        print(json.dumps(entry.get("security", entry.get("core", {})),
                         ensure_ascii=False, indent=2)[:800], flush=True)

        del md, tk
        gc.collect()
        torch.cuda.empty_cache()

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n완료: {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()