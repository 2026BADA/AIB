"""
[CORES03] Core Script 3/3 -- Merge
역할: 자연화 결과 병합 및 최종 검증
관련 문서: AIB 개발 마크다운 섹션 5-(0)-(c), 섹션 6-(4)-(a)

실행 위치: 로컬 또는 Runpod (GPU 불필요)
입력: interim/train_pre_naturalize.jsonl, interim/valid_pre_naturalize.jsonl,
      interim/judgment_natural.jsonl
출력: processed/train.jsonl, processed/valid.jsonl, processed/dataset.zip
      (train/valid jsonl은 용량이 커서 git 추적 대상이 아니며, dataset.zip만 추적된다.
       Runpod에서는 git pull 후 dataset.zip을 풀어 학습 입력을 확보한다.)
이전 단계: CORES02 (Naturalize)
다음 단계: 없음 (최종 단계)

사용법:
    python CORES03.py --base .
"""

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def verdict_of(output: str):
    m = re.search(r"종합 판정: (.+)", output)
    return m.group(1).strip() if m else None


def verify(rows):
    """학습 데이터 무결성 검증 (섹션 6-(4)-(a) 형식 검증)."""
    errors = Counter()

    for r in rows:
        if not r["instruction"].strip() or not r["output"].strip():
            errors["빈 instruction/output"] += 1
            continue

        if r["task"] != "judgment":
            continue

        # 조건 수와 판정 수 일치 확인
        n_cond = len(re.findall(r"조건 \d+\.", r["instruction"]))
        n_verdict = len(re.findall(r"→ (적합|부적합|판단불가)", r["output"]))
        if n_cond != n_verdict:
            errors["조건-판정 수 불일치"] += 1
            continue

        # 종합 판정이 조건별 판정으로부터 도출되는 값과 일치하는지 확인
        verdicts = re.findall(r"→ (적합|부적합|판단불가)", r["output"])
        if "판단불가" in verdicts:
            expected = "판정 불완전"
        elif all(v == "적합" for v in verdicts):
            expected = "전체 적합"
        elif all(v == "부적합" for v in verdicts):
            expected = "부적합"
        else:
            expected = "부분 적합"

        if verdict_of(r["output"]) != expected:
            errors["종합 판정 불일치"] += 1

    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".", type=Path,
                    help="interim/, processed/ 가 있는 상위 폴더")
    args = ap.parse_args()
    interim = args.base / "interim"
    out_dir = args.base / "processed"
    if not interim.exists():
        raise SystemExit(f"interim 폴더가 없습니다: {interim.resolve()}\n"
                         f"CORES01.py 를 먼저 실행하십시오.")
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_jsonl(interim / "train_pre_naturalize.jsonl")
    valid = load_jsonl(interim / "valid_pre_naturalize.jsonl")

    nat_path = interim / "judgment_natural.jsonl"
    if nat_path.exists():
        nat = load_jsonl(nat_path)
        # instruction의 조건 부분이 바뀌었으므로 input(지문) 기준으로 매칭
        nat_map = {}
        for r in nat:
            nat_map.setdefault(r["input"][:300], []).append(r)

        merged, n_replaced = [], 0
        used = Counter()
        for r in train:
            if r["task"] == "judgment":
                key = r["input"][:300]
                cands = nat_map.get(key, [])
                idx = used[key]
                if idx < len(cands):
                    merged.append(cands[idx])
                    used[key] += 1
                    n_replaced += 1
                    continue
            merged.append(r)
        train = merged
        print(f"자연화 반영: {n_replaced}건")
    else:
        print("judgment_natural.jsonl 없음 — 규칙 생성본 그대로 사용")

    # 최종 검증
    for name, rows in [("train", train), ("valid", valid)]:
        errors = verify(rows)
        print(f"\n[{name}] {len(rows)}건")
        print("  과제별:", dict(Counter(r["task"] for r in rows)))
        jv = Counter(verdict_of(r["output"]) for r in rows
                     if r["task"] == "judgment")
        if jv:
            print("  판정 분포:", dict(jv))
        if errors:
            print("  검증 오류:", dict(errors))
        else:
            print("  검증 통과 (오류 없음)")

    # 오류 샘플 제거 후 저장
    for name, rows in [("train", train), ("valid", valid)]:
        clean = [r for r in rows if not verify([r])]
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in clean:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nprocessed/{name}.jsonl 저장: {len(clean)}건 "
              f"(제거 {len(rows) - len(clean)}건)")

    # train.jsonl/valid.jsonl은 용량이 커서(140MB대) GitHub 100MB 제한에 걸려
    # git으로 직접 추적할 수 없다. 대신 압축본(dataset.zip, 50MB대)만 추적하고,
    # Runpod에서는 git pull 후 이 zip을 풀어 학습 입력을 확보한다(README 참조).
    zip_path = out_dir / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ["train", "valid"]:
            zf.write(out_dir / f"{name}.jsonl", arcname=f"{name}.jsonl")
    print(f"\nprocessed/dataset.zip 저장: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()