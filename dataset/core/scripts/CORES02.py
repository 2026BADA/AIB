"""
[CORES02] Core Script 2/3 -- Naturalize
역할: 조건 부합성 판정 데이터 자연화 (EXAONE 추론)
관련 문서: AIB 개발 마크다운 섹션 5-(0)-(c)-(ii)

실행 위치: Runpod (EXAONE 추론, GPU 필요)
입력: dataset/core/processed/naturalize_input.jsonl
출력: dataset/core/processed/naturalize_output.jsonl
이전 단계: CORES01 (Build)
다음 단계: CORES03 (Merge)

핵심 원칙:
    판정 라벨(적합/부적합/판단불가)과 근거는 규칙으로 확정된 정답이므로
    절대 변경하지 않는다. EXAONE은 조건문의 표현만 자연스럽게 다듬는다.
    (섹션 5-(0)-(c) [주의] 참조)

사용법:
    python CORES02.py --base /workspace/AIB/dataset/core
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

MODEL_NAME = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
COMMIT = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

BATCH_SIZE = 16
MAX_NEW_TOKENS = 64

SYSTEM = (
    "당신은 문장을 다듬는 편집자입니다. 주어진 조건문을 자연스러운 한국어로 "
    "재작성하십시오. 의미를 바꾸지 말고 표현만 다듬으십시오. "
    "재작성한 조건문 한 줄만 출력하고 다른 말은 덧붙이지 마십시오."
)

PROMPT = """다음 조건문은 기계적으로 생성되어 어색합니다. 자연스러운 조건문으로 재작성하십시오.

원본: {condition}

규칙:
- 자료가 특정 내용을 다루는지 묻는 조건문 형태를 유지하십시오.
- 질문 어투("~는가", "~일까")가 중첩되지 않도록 하십시오.
- 핵심 키워드는 반드시 보존하십시오.
- 한 문장으로 작성하십시오.

재작성:"""


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, revision=COMMIT
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        revision=COMMIT,
    )
    model.eval()
    return tokenizer, model


def extract_conditions(instruction: str):
    """instruction에서 '조건 N. ...' 목록 추출."""
    return re.findall(r"조건 \d+\. (.+)", instruction)


@torch.no_grad()
def naturalize_batch(tokenizer, model, conditions):
    prompts = []
    for c in conditions:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT.format(condition=c)},
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        )

    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    truncation=True, max_length=512).to("cuda")
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    results = []
    for i in range(len(conditions)):
        gen = out[i][enc["input_ids"].shape[-1]:]
        text = tokenizer.decode(gen, skip_special_tokens=True).strip()
        text = text.split("\n")[0].strip().strip('"').strip()
        # 생성 실패 시 원본 유지
        results.append(text if 5 < len(text) < 200 else conditions[i])
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/workspace/AIB/dataset/core", type=Path,
                    help="processed 폴더가 있는 상위 폴더")
    args = ap.parse_args()

    in_path = args.base / "processed" / "naturalize_input.jsonl"
    out_path = args.base / "processed" / "naturalize_output.jsonl"

    if not in_path.exists():
        raise SystemExit(f"입력 파일이 없습니다: {in_path}\n"
                         f"CORES01.py 실행 후 processed 폴더를 "
                         f"Runpod에 업로드하십시오.")

    rows = [json.loads(l) for l in open(in_path, encoding="utf-8")]
    print(f"자연화 대상: {len(rows)}건")

    # 전체 조건문을 평탄화하여 배치 처리 (중복 제거로 호출 절감)
    all_conditions = []
    for r in rows:
        all_conditions.extend(extract_conditions(r["instruction"]))
    unique = sorted(set(all_conditions))
    print(f"고유 조건문: {len(unique)}건")

    tokenizer, model = load_model()
    print("모델 로드 완료")

    mapping = {}
    t0 = time.time()
    for i in range(0, len(unique), BATCH_SIZE):
        batch = unique[i:i + BATCH_SIZE]
        for src, dst in zip(batch, naturalize_batch(tokenizer, model, batch)):
            mapping[src] = dst
        if (i // BATCH_SIZE) % 20 == 0:
            done = min(i + BATCH_SIZE, len(unique))
            elapsed = time.time() - t0
            eta = elapsed / max(done, 1) * (len(unique) - done) / 60
            print(f"  {done}/{len(unique)} ({elapsed/60:.1f}분 경과, "
                  f"잔여 약 {eta:.1f}분)")

    # 원본 샘플에 자연화 결과 반영 (판정 라벨과 근거는 불변)
    n_changed = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            inst, outp = r["instruction"], r["output"]
            for src in extract_conditions(inst):
                dst = mapping.get(src, src)
                if dst != src:
                    inst = inst.replace(src, dst)
                    outp = outp.replace(src, dst)   # output의 조건 재기술도 동기화
                    n_changed += 1
            r["instruction"], r["output"] = inst, outp
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n완료: {out_path}")
    print(f"조건문 치환: {n_changed}건 / 소요 {(time.time()-t0)/60:.1f}분")
    print("\n다음 단계: merge_naturalized.py 로 train.jsonl에 반영")


if __name__ == "__main__":
    main()