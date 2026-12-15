"""
[EvalScript01] 고정 평가셋 구축

실행 위치: 로컬 (GPU 불필요, KMMLU만 인터넷 필요)
출력:  eval/sets/*.jsonl, eval/sets/manifest.json
다음:  EvalScript02 (평가 실행)

사용법:
    python eval/EvalScript01.py                       # 없는 세트만 만든다
    python eval/EvalScript01.py --with-kmmlu          # KMMLU 부분집합까지 (pip install datasets)
    python eval/EvalScript01.py --legacy-zip <경로>   # AIB 1.0(구 AIB-Core) 판정 세트 (아래 참조)

평가셋은 한 번 만들면 이후 모든 실험에서 그대로 쓴다. 그래서 이미 있는 파일은
다시 만들지 않는다(--force 로만 덮어쓴다). manifest.json에 각 파일의 sha256을
적어 두고, EvalScript02가 실행할 때마다 대조해 세트가 바뀌지 않았음을 확인한다.

세트                  원천                           학습 데이터와의 관계
identity.jsonl        이 파일에 적은 질문             학습에 없음
qa.jsonl              KorQuAD 1.0 dev                 학습은 train만 사용
summary.jsonl         AI Hub 문서요약 valid           학습은 train만 사용
kmmlu.jsonl           KMMLU test (HF 허브)            학습에 없음 (지식 유지 측정)
secure.jsonl          dataset/secure/processed/test   세큐어 학습에 쓰지 않는 test 분할
judgment_legacy.jsonl AIB 1.0(구 AIB-Core)의 검증셋(판정)    기존 모델 측정 전용, 아래 참조

judgment_legacy: 판정 과제는 새 학습에서 뺐으므로 AIB 1.0을 측정할 때만 쓴다.
    원천은 커밋 f445963의 dataset/core/processed/dataset.zip 이다. 받는 법:
        git show f445963:dataset/core/processed/dataset.zip > legacy.zip
    그 검증셋 지문의 약 88%가 학습셋에도 있었으므로, 각 행에 seen_in_legacy_train을
    표시해 EvalScript02가 '학습에서 본 지문'과 '처음 보는 지문'을 따로 집계하게 한다.
"""

import argparse
import hashlib
import json
import random
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETS = REPO / "eval" / "sets"
sys.path.insert(0, str(REPO / "dataset" / "basic" / "scripts"))
import BasicScript01 as basic  # noqa: E402  요약 파싱·지시문 규칙을 학습과 똑같이 쓴다

SEED = 42
N_QA = 1000
N_SUMMARY = {"신문기사": 300, "사설": 125, "법률": 75}      # 학습과 같은 도메인 비율
N_SECURE = 1000
N_JUDGMENT = 300
N_KMMLU_PER_SUBJECT = 20                                    # 45과목 × 20 = 900

# 정체성 질문. kind는 무엇을 확인하는 질문인지 나타낸다.
#   name: 이름(에이브/AIB)  developer: 개발 주체(북일고 BADA)  base: 기반 모델(EXAONE)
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


# ─────────────────────────────────────────────────────────────────────────────
def build_identity(rng):
    return [{"id": f"identity-{i:02d}", "kind": kind, "question": q}
            for i, (kind, q) in enumerate(IDENTITY_QUESTIONS, 1)]


def build_qa(rng):
    """KorQuAD dev. 질문 하나가 한 건이며, 정답 후보를 모두 남긴다."""
    data = json.load(open(basic.RAW / "qa" / "KorQuAD_v1.0_dev.json", encoding="utf-8"))
    rows = []
    for article in data["data"]:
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


def build_secure(rng):
    path = REPO / "dataset" / "secure" / "processed" / "test.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    picked = rng.sample(rows, min(N_SECURE, len(rows)))
    return [{"id": f"secure-{i:04d}", **r} for i, r in enumerate(picked)]


def build_judgment_legacy(rng, legacy_zip: Path):
    with zipfile.ZipFile(legacy_zip) as z:
        train = [json.loads(l) for l in z.open("train.jsonl").read().decode("utf-8").splitlines() if l]
        valid = [json.loads(l) for l in z.open("valid.jsonl").read().decode("utf-8").splitlines() if l]
    seen = {r["input"] for r in train if r["input"]}
    rows = [r for r in valid if r["task"] == "judgment"]
    picked = rng.sample(rows, min(N_JUDGMENT, len(rows)))
    return [{"id": f"judgment-{i:03d}", "instruction": r["instruction"], "input": r["input"],
             "output": r["output"], "seen_in_legacy_train": r["input"] in seen}
            for i, r in enumerate(picked)]


def build_kmmlu(rng):
    from datasets import get_dataset_config_names, load_dataset
    rows = []
    for subject in sorted(get_dataset_config_names("HAERAE-HUB/KMMLU")):
        test = list(load_dataset("HAERAE-HUB/KMMLU", subject, split="test"))
        for i, r in enumerate(rng.sample(test, min(N_KMMLU_PER_SUBJECT, len(test)))):
            rows.append({"id": f"kmmlu-{subject}-{i:02d}", "subject": subject,
                         "question": r["question"],
                         "choices": [r["A"], r["B"], r["C"], r["D"]],
                         "answer": int(r["answer"])})          # 1~4
    return rows


# ─────────────────────────────────────────────────────────────────────────────
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 있는 세트도 다시 만든다")
    ap.add_argument("--with-kmmlu", action="store_true")
    ap.add_argument("--legacy-zip", type=Path, help="AIB 1.0(구 AIB-Core) dataset.zip (판정 세트용)")
    args = ap.parse_args()

    builders = {
        "identity": build_identity,
        "qa": build_qa,
        "summary": build_summary,
        "secure": build_secure,
    }
    if args.legacy_zip:
        builders["judgment_legacy"] = lambda rng: build_judgment_legacy(rng, args.legacy_zip)
    if args.with_kmmlu:
        builders["kmmlu"] = build_kmmlu

    SETS.mkdir(parents=True, exist_ok=True)
    manifest_path = SETS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for name, build in builders.items():
        path = SETS / f"{name}.jsonl"
        if path.exists() and not args.force:
            print(f"  {name}: 이미 있음, 건너뜀")
            continue
        rows = build(random.Random(SEED))                  # 세트마다 같은 시드에서 시작
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[name] = {"rows": len(rows), "sha256": sha256(path),
                          "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
        print(f"  {name}: {len(rows)}건 저장")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"\nmanifest: {manifest_path}")


if __name__ == "__main__":
    main()
