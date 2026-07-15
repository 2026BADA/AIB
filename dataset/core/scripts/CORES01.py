"""
[CORES01] Core Script 1/3 -- Build
역할: 에이브 코어 학습 데이터 구축
관련 문서: AIB 개발 마크다운 섹션 5-(0), 섹션 9-(1)

실행 위치: 로컬 (GPU 불필요)
입력: raw/{chat, qa, summary/train}/ 원본 파일
출력: interim/ 하위 train_pre_naturalize.jsonl, valid_pre_naturalize.jsonl,
      judgment_rule.jsonl (Runpod 자연화용)
이전 단계: 없음 (최초 단계)
다음 단계: CORES02 (Naturalize)

사용법:
    python CORES01.py --base .
    (--base 는 raw/, interim/ 이 있는 dataset/core 최상위 폴더.)

    예) AIB/dataset/core 안에서 실행하는 경우
        cd dataset/core
        python CORES01.py --base .
"""

import argparse
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 목표 규모 (섹션 5-(0) 기준)
# ─────────────────────────────────────────────────────────────────────────────
TARGET_SUMMARY = 27000      # 요약 (25,000~30,000)
TARGET_QA = 17000           # 질의응답 (15,000~20,000)
TARGET_JUDGMENT = 6000      # 조건 부합성 판정 (5,000~8,000)
TARGET_CHAT = 17000         # 일반 대화 (15,000~20,000)

# 요약 데이터 도메인 균형 (섹션 5-(0)-(a))
SUMMARY_DOMAIN_RATIO = {"신문기사": 0.60, "사설": 0.25, "법률": 0.15}

VALID_RATIO = 0.10          # train 90 / valid 10


# ─────────────────────────────────────────────────────────────────────────────
# 공통 유틸
# ─────────────────────────────────────────────────────────────────────────────
def make_sample(instruction, output, input_text="", task=""):
    """EXAONE SFT 학습용 통일 스키마."""
    return {
        "task": task,
        "instruction": instruction,
        "input": input_text,
        "output": output,
    }


def find_file(base: Path, name: str) -> Path:
    """base 하위를 재귀 탐색하여 파일을 찾는다.

    dataset_core/요약, dataset_core/일반대화 등 하위 폴더로 분류된
    구조에서도 원본 파일을 찾을 수 있도록 한다.
    """
    direct = base / name
    if direct.exists():
        return direct
    hits = list(base.rglob(name))
    if not hits:
        raise FileNotFoundError(
            f"{name} 을(를) {base} 하위에서 찾을 수 없습니다. "
            f"--base 경로를 확인하십시오."
        )
    return hits[0]


def dedup(samples):
    """instruction + input 조합 기준 중복 제거."""
    seen, result = set(), []
    for s in samples:
        key = (s["instruction"], s["input"][:200])
        if key in seen:
            continue
        seen.add(key)
        result.append(s)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# (1) 일반 대화: KoAlpaca v1.0 + v1.1
# ─────────────────────────────────────────────────────────────────────────────
def build_chat(base: Path, target: int):
    chat_dir = base / "raw" / "chat"
    samples = []

    # v1.0: 단문 응답 (output 중앙값 59자)
    with open(find_file(chat_dir, "ko_alpaca_data.json"), encoding="utf-8") as f:
        for row in json.load(f):
            out = row["output"].strip()
            if not out:                      # 빈 output 10건 제거
                continue
            samples.append(
                make_sample(row["instruction"].strip(), out,
                            row.get("input", "").strip(), "chat")
            )
    n_v10 = len(samples)

    # v1.1: 장문 응답 (output 중앙값 322자) — 서술형 학습에 유리하여 비중 상향
    v11 = []
    with open(find_file(chat_dir, "KoAlpaca_v1.1.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out = row["output"].strip()
            if not out:
                continue
            v11.append(make_sample(row["instruction"].strip(), out, "", "chat"))

    samples = dedup(samples)
    v11 = dedup(v11)

    # v1.1을 60%, v1.0을 40%로 배분 (섹션 5-(0)-(d): v1.1 비중 상향)
    n_v11 = min(len(v11), int(target * 0.6))
    n_v10 = min(len(samples), target - n_v11)
    result = random.sample(v11, n_v11) + random.sample(samples, n_v10)
    random.shuffle(result)

    print(f"  일반 대화: {len(result)}건 (v1.1 {n_v11}, v1.0 {n_v10})")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# (2) 질의응답: KorQuAD 1.0
# ─────────────────────────────────────────────────────────────────────────────
def load_korquad(path: Path):
    """(context, question, answer, answer_start) 튜플 목록 반환."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                if not qa.get("answers"):
                    continue
                ans = qa["answers"][0]
                # 정답이 지문에 실제 존재하는지 검증 (섹션 5-(0)-(b))
                if ans["text"] not in ctx:
                    continue
                rows.append((ctx, qa["question"].strip(),
                             ans["text"].strip(), ans["answer_start"]))
    return rows


QA_INSTRUCTIONS = [
    "다음 자료를 읽고 질문에 답하십시오.",
    "제시된 자료를 근거로 아래 질문에 답변하십시오.",
    "아래 자료에서 질문의 답을 찾아 제시하십시오.",
]


def build_qa(rows, target: int):
    samples = []
    for ctx, q, ans, _ in rows:
        instruction = f"{random.choice(QA_INSTRUCTIONS)}\n\n질문: {q}"
        samples.append(make_sample(instruction, ans, ctx, "qa"))
    samples = dedup(samples)
    result = random.sample(samples, min(target, len(samples)))
    print(f"  질의응답: {len(result)}건")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# (3) 조건 부합성 판정: KorQuAD 재활용 규칙 생성
#     적합 / 부적합 / 판단불가를 각 1/3씩 배분 (판정 균형 원칙)
# ─────────────────────────────────────────────────────────────────────────────
JUDGMENT_INSTRUCTION = (
    "다음 자료가 아래 조건에 부합하는지 판정하십시오.\n"
    "각 조건에 대해 적합/부적합/판단불가 중 하나로 판정하고 근거를 제시한 뒤, "
    "종합 판정을 내리십시오."
)

# 판단불가 유도용: 원문에 없을 법한 조건 템플릿
UNANSWERABLE_TEMPLATES = [
    "이 자료는 {}에 관한 정보를 포함하는가",
    "이 자료에서 {}을(를) 확인할 수 있는가",
]


def question_to_condition(question: str, answer: str) -> str:
    """질문과 정답을 조건문으로 변환.

    예) Q "바그너는 무엇을 쓰고자 했는가" / A "교향곡"
        → "이 자료는 교향곡에 관한 내용을 포함하는가"
    """
    # 의문 어미 제거 후 핵심 명사구 추출
    topic = re.sub(r"[?？]", "", question).strip()
    topic = re.sub(r"(무엇|누구|언제|어디|어떤|어느|몇|왜|어떻게)\S*", "", topic).strip()
    topic = re.sub(r"\s+", " ", topic)
    if len(topic) > 40:
        topic = topic[:40].rsplit(" ", 1)[0]
    return f"이 자료는 {answer}와(과) 관련하여 {topic} 내용을 담고 있는가"


def corrupt_answer(answer: str, pool: list) -> str:
    """정답을 다른 값으로 치환하여 부적합 조건 생성."""
    for _ in range(10):
        cand = random.choice(pool)
        if cand != answer and cand not in answer and answer not in cand:
            return cand
    return answer + " 아님"


def build_judgment(rows, target: int):
    """rows: load_korquad 결과. 각 판정 유형을 1/3씩 생성."""
    answer_pool = list({r[2] for r in rows})
    per_type = target // 3

    # 지문별로 묶어 판단불가 조건 생성 시 다른 지문의 질문을 활용
    by_ctx = {}
    for ctx, q, ans, start in rows:
        by_ctx.setdefault(ctx, []).append((q, ans, start))
    ctx_list = list(by_ctx.keys())

    def evidence_span(ctx, ans):
        """정답 주변 문장을 근거로 추출."""
        idx = ctx.find(ans)
        if idx < 0:
            return ans
        left = max(0, ctx.rfind(".", 0, idx) + 1)
        right = ctx.find(".", idx)
        right = len(ctx) if right < 0 else right + 1
        return ctx[left:right].strip()

    pool_fit, pool_unfit, pool_unknown = [], [], []

    for ctx in ctx_list:
        qas = by_ctx[ctx]
        # 지문당 각 판정 유형을 최대 3개까지 생성 (복수 조건 구성용)
        picks = random.sample(qas, min(3, len(qas)))

        for q, ans, _ in picks:
            # 적합: 지문에 답이 있는 조건
            pool_fit.append({
                "ctx": ctx,
                "condition": question_to_condition(q, ans),
                "verdict": "적합",
                "evidence": f"자료에 다음 내용이 확인됩니다. {evidence_span(ctx, ans)}",
            })

            # 부적합: 정답을 다른 값으로 치환
            wrong = corrupt_answer(ans, answer_pool)
            pool_unfit.append({
                "ctx": ctx,
                "condition": question_to_condition(q, wrong),
                "verdict": "부적합",
                "evidence": (f"자료는 해당 내용을 다루지 않습니다. "
                             f"관련 서술에서 확인되는 것은 {ans}입니다."),
            })

            # 판단불가: 다른 지문의 질문을 부여 (현재 지문에 정보 없음)
            other = random.choice(ctx_list)
            if other == ctx:
                continue
            oq, oans, _ = random.choice(by_ctx[other])
            if oans in ctx:      # 우연히 포함되면 판단불가가 성립하지 않음
                continue
            pool_unknown.append({
                "ctx": ctx,
                "condition": random.choice(UNANSWERABLE_TEMPLATES).format(oans),
                "verdict": "판단불가",
                "evidence": "자료에 해당 항목에 관한 서술이 없어 확인할 수 없습니다.",
            })

    print(f"    풀 생성: 적합 {len(pool_fit)}, 부적합 {len(pool_unfit)}, "
          f"판단불가 {len(pool_unknown)}")

    # 단일 조건 50% / 복수 조건(2~4개) 50%
    # 복수 조건은 종합 판정 유형(전체 적합/부적합/부분 적합/판정 불완전)이
    # 균형을 이루도록 목표 유형을 먼저 정하고 그에 맞는 조건을 선택한다.
    by_ctx_pool = {}
    for pool, label in [(pool_fit, "적합"), (pool_unfit, "부적합"),
                        (pool_unknown, "판단불가")]:
        for u in pool:
            by_ctx_pool.setdefault(u["ctx"], {}).setdefault(label, []).append(u)

    # 세 판정을 모두 보유한 지문만 복수 조건 구성에 사용
    usable = [c for c, d in by_ctx_pool.items() if len(d) == 3]

    samples = []
    n_single = target // 2
    n_multi = target - n_single

    # 단일 조건: 세 판정 균등
    singles = []
    for pool in (pool_fit, pool_unfit, pool_unknown):
        singles += random.sample(pool, min(n_single // 3, len(pool)))
    random.shuffle(singles)
    for u in singles[:n_single]:
        samples.append(render_judgment([u]))

    # 복수 조건: 종합 판정 4유형 균등
    combos = ["전체 적합", "부적합", "부분 적합", "판정 불완전"]
    per_combo = n_multi // len(combos)
    random.shuffle(usable)
    ci = 0
    for combo in combos:
        made = 0
        while made < per_combo and ci < len(usable):
            ctx = usable[ci]
            ci += 1
            d = by_ctx_pool[ctx]
            k = random.randint(2, 4)

            if combo == "전체 적합":
                labels = ["적합"] * k
            elif combo == "부적합":
                labels = ["부적합"] * k
            elif combo == "부분 적합":
                labels = ["적합", "부적합"] + random.choices(
                    ["적합", "부적합"], k=k - 2)
            else:  # 판정 불완전 — 판단불가를 반드시 포함
                labels = ["판단불가"] + random.choices(
                    ["적합", "부적합"], k=k - 1)
            random.shuffle(labels)

            group, used = [], set()
            ok = True
            for lb in labels:
                cand = [u for u in d[lb] if id(u) not in used]
                if not cand:
                    ok = False
                    break
                pick = random.choice(cand)
                used.add(id(pick))
                group.append(pick)
            if not ok or len(group) < 2:
                continue

            samples.append(render_judgment(group))
            made += 1

    random.shuffle(samples)
    print(f"  조건 부합성 판정: {len(samples)}건 "
          f"(단일 {n_single}, 복수 {len(samples) - n_single})")
    return samples


def summarize_verdicts(verdicts):
    """종합 판정 규칙 (섹션 0-(1))."""
    if "판단불가" in verdicts:
        return "판정 불완전"
    if all(v == "적합" for v in verdicts):
        return "전체 적합"
    if all(v == "부적합" for v in verdicts):
        return "부적합"
    return "부분 적합"


def render_judgment(group):
    ctx = group[0]["ctx"]
    lines = ["조건별 판정:", ""]
    for idx, u in enumerate(group, 1):
        lines.append(f"조건 {idx}. {u['condition']}")
        lines.append(f"→ {u['verdict']}")
        lines.append(f"   근거: {u['evidence']}")
        lines.append("")

    verdicts = [u["verdict"] for u in group]
    overall = summarize_verdicts(verdicts)
    lines.append(f"종합 판정: {overall}")

    n_fit = verdicts.count("적합")
    n_unfit = verdicts.count("부적합")
    n_unknown = verdicts.count("판단불가")
    detail = []
    if n_fit:
        detail.append(f"충족 조건 {n_fit}건")
    if n_unfit:
        detail.append(f"미충족 조건 {n_unfit}건")
    if n_unknown:
        detail.append(f"자료만으로 확인 불가한 조건 {n_unknown}건")
    lines.append(", ".join(detail) + "입니다.")

    cond_text = "\n".join(
        f"조건 {i}. {u['condition']}" for i, u in enumerate(group, 1)
    )
    instruction = f"{JUDGMENT_INSTRUCTION}\n\n{cond_text}"
    return make_sample(instruction, "\n".join(lines), ctx, "judgment")


# ─────────────────────────────────────────────────────────────────────────────
# (4) 요약: AI Hub 문서요약 텍스트
# ─────────────────────────────────────────────────────────────────────────────
SUMMARY_INSTRUCTIONS = {
    "short": ["다음 자료를 한 문장으로 요약하십시오.",
              "아래 자료의 핵심을 한 문장으로 정리하십시오."],
    "medium": ["다음 자료의 핵심 내용을 요약하십시오.",
               "아래 자료를 읽고 주요 내용을 정리하십시오."],
    "long": ["다음 자료를 상세히 요약하십시오.",
             "아래 자료의 내용을 항목별로 정리하여 요약하십시오."],
}


def iter_aihub_records(zip_path: Path):
    """AI Hub 문서요약 zip에서 (원문, 생성요약) 추출.

    AI Hub 스키마는 배포본에 따라 다르므로 후보 키를 순회하여 대응한다.
    """
    doc_keys = ["passage", "text", "original", "article_original", "documents"]
    sum_keys = ["summary", "abstractive", "abstractive_summary", "summary_text"]

    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".json"):
                continue
            with z.open(name) as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    continue

            # 최상위가 dict이면 리스트를 담은 키를 탐색
            if isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        data = v
                        break
            if not isinstance(data, list):
                continue

            for row in data:
                if not isinstance(row, dict):
                    continue
                doc = summ = None
                for k in doc_keys:
                    if k in row and row[k]:
                        doc = row[k]
                        break
                for k in sum_keys:
                    if k in row and row[k]:
                        summ = row[k]
                        break
                if doc is None or summ is None:
                    continue
                # 문장 리스트 형태이면 결합
                if isinstance(doc, list):
                    doc = " ".join(
                        s.get("sentence", "") if isinstance(s, dict) else str(s)
                        for s in doc
                    )
                if isinstance(summ, list):
                    summ = " ".join(str(s) for s in summ)
                doc, summ = str(doc).strip(), str(summ).strip()
                if len(doc) < 200 or len(summ) < 20:
                    continue
                yield doc, summ


def build_summary(base: Path, target: int):
    summary_train_dir = base / "raw" / "summary" / "train"
    domain_files = {
        "신문기사": list(summary_train_dir.glob("신문기사_train*.zip")),
        "사설": list(summary_train_dir.glob("사설_train*.zip")),
        "법률": list(summary_train_dir.glob("법률_train*.zip")),
    }
    if not any(domain_files.values()):
        print("  요약: AI Hub zip 파일 없음 — 건너뜀")
        print(f"        ({summary_train_dir} 하위에서 *_train_original.zip 을 탐색함)")
        return []

    result = []
    for domain, ratio in SUMMARY_DOMAIN_RATIO.items():
        quota = int(target * ratio)
        collected = []
        for zp in domain_files.get(domain, []):
            for doc, summ in iter_aihub_records(zp):
                collected.append((doc, summ))
                if len(collected) >= quota * 3:   # 표본 여유 확보
                    break
            if len(collected) >= quota * 3:
                break

        picked = random.sample(collected, min(quota, len(collected)))
        for doc, summ in picked:
            # 요약 길이 다양화 (섹션 5-(0)-(a) 구성 방침)
            n_sent = summ.count(".") + 1
            level = "short" if n_sent <= 1 else ("medium" if n_sent <= 3 else "long")
            instruction = random.choice(SUMMARY_INSTRUCTIONS[level])
            result.append(make_sample(instruction, summ, doc, "summary"))
        print(f"    {domain}: {len(picked)}건 (목표 {quota})")

    result = dedup(result)
    random.shuffle(result)
    print(f"  요약: {len(result)}건")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".", type=Path,
                    help="raw/, interim/ 이 있는 dataset/core 최상위 폴더")
    args = ap.parse_args()
    base = args.base

    if not base.exists():
        raise SystemExit(f"경로가 존재하지 않습니다: {base.resolve()}")
    if not (base / "raw").exists():
        raise SystemExit(f"raw/ 폴더가 없습니다: {(base / 'raw').resolve()}")
    print(f"기준 경로: {base.resolve()}\n")

    out_dir = base / "interim"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] 일반 대화")
    chat = build_chat(base, TARGET_CHAT)

    print("[2/4] 질의응답")
    kq_rows = load_korquad(find_file(base / "raw" / "qa", "KorQuAD_v1.0_train.json"))
    qa = build_qa(kq_rows, TARGET_QA)

    print("[3/4] 조건 부합성 판정")
    judgment = build_judgment(kq_rows, TARGET_JUDGMENT)

    print("[4/4] 요약")
    summary = build_summary(base, TARGET_SUMMARY)

    allsamples = chat + qa + judgment + summary
    random.shuffle(allsamples)

    n_valid = int(len(allsamples) * VALID_RATIO)
    valid, train = allsamples[:n_valid], allsamples[n_valid:]

    for name, rows in [("train", train), ("valid", valid)]:
        with open(out_dir / f"{name}_pre_naturalize.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 자연화 대상 추출 (판정 데이터만, Runpod에서 EXAONE으로 처리)
    naturalize = [r for r in train if r["task"] == "judgment"]
    with open(out_dir / "judgment_rule.jsonl", "w", encoding="utf-8") as f:
        for r in naturalize:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n─── 구축 결과 ───")
    print(f"train: {len(train)}건 / valid: {len(valid)}건")
    print("과제별 분포:", dict(Counter(r["task"] for r in allsamples)))
    jv = Counter(
        re.search(r"종합 판정: (\S+)", r["output"]).group(1)
        for r in allsamples if r["task"] == "judgment"
    )
    print("판정 종합 분포:", dict(jv))
    print(f"자연화 대상: {len(naturalize)}건 → judgment_rule.jsonl")


if __name__ == "__main__":
    main()