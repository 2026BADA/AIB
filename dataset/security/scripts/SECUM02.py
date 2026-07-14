"""
[SECUM02] Security Module -- ReviewSampling
역할: 행 단위 유형 분류(current_type)·검토 제안(review_row) 제공 + needs_review 표본 추출 도구
사용처: SECUS02 (Build)가 current_type/review_row를 import해서 사용

독립 실행 단계가 아니며, 단독 실행 시(main())에는 needs_review 표본을 뽑아
prepared_dataset/reports/에 검수용 리포트를 별도로 생성하는 보조 도구로 동작한다.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "prepared_dataset"
REPORTS = PREPARED / "reports"

REVIEW_SAMPLE_PATH = PREPARED / "needs_review_sample_review.csv"
REVIEW_REPORT_PATH = REPORTS / "needs_review_sample_audit.md"
REVIEW_SUMMARY_PATH = REPORTS / "needs_review_sample_summary.json"

URL_HINT_RE = re.compile(
    r"(?i)(<URL>|<KNOWN_BAD_URL>|https?://|hxxps?://|www\.|[a-z0-9*①-⑨ⓐ-ⓩ㉠-㉭._-]{2,}\s*[\.\u2024]\s*com|"
    r"\.com|닷컴|쩜\s*컴|주소|링크)"
)
PHONE_PROBLEM_RE = re.compile(r"(휴대폰|핸드폰|폰|액정).{0,16}(고장|분실|나가|망가|수리|안되)")
FAMILY_RE = re.compile(r"엄마|아빠|아들|딸|형|누나|동생|어머니|아버지")
GIFT_RE = re.compile(r"상품권|기프트|문화상품권|구글\s*기프트|gift\s*card", re.IGNORECASE)
MONEY_RE = re.compile(r"송금|입금|계좌|이체|만원|원\b|대출|투자|수익|출금")
CREDENTIAL_RE = re.compile(
    r"인증\s*번호|비밀번호|본인\s*인증|로그인|otp|계정|해외IP|차단|password|verify|verification",
    re.IGNORECASE,
)
PERSONAL_RE = re.compile(r"주민|민증|신분증|카드\s*(앞|뒤|번호)|개인정보|ssn", re.IGNORECASE)
DELIVERY_RE = re.compile(
    r"택배|배송|운송장|통관|쿠팡|로켓|로캣|cj\s*대한통운|롯데택배|한진택배|우체국|"
    r"물품|주소\s*(확인|변경|오류|잘못|모호|불명)|배송지",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(r"결제|승인|출금|구매|취소|해외결제|카드", re.IGNORECASE)
GOV_RE = re.compile(r"경찰|검찰|국세청|관세청|건강보험|국민건강|건강검진|질병관리|정부|민원")
FINANCE_RE = re.compile(r"은행|카드사|캐피탈|대출|금융|bank|loan|credit", re.IGNORECASE)
GAMBLING_SPAM_RE = re.compile(
    r"슬롯|카지노|토토|릴게임|롤링|충전|첫\s*충|환전|보너스|쿠폰|이벤트|무료|가입|배당|바카라|"
    r"slot|casino|bonus|coupon|promo",
    re.IGNORECASE,
)
NORMAL_DELIVERY_RE = re.compile(r"배송\s*완료|배달\s*완료|집하\s*안내|운송장번호|고객센터")
FLIGHT_RE = re.compile(r"\bflight\b|boarding|gate\s+[a-z0-9]+", re.IGNORECASE)


def text_of(row: pd.Series) -> str:
    return str(row.get("masked_text", "")).replace("\r", " ").replace("\n", " ").strip()


def current_type(row: pd.Series) -> str:
    if row["label"] == "phishing":
        return str(row["phishing_type"])
    return str(row["non_phishing_type"])


def review_row(row: pd.Series) -> dict[str, str]:
    text = text_of(row)
    source_label = str(row["source_label"])
    has_url_hint = bool(URL_HINT_RE.search(text))
    has_family = bool(FAMILY_RE.search(text))
    has_phone_problem = bool(PHONE_PROBLEM_RE.search(text))
    has_gift = bool(GIFT_RE.search(text))
    has_money = bool(MONEY_RE.search(text))
    has_credential = bool(CREDENTIAL_RE.search(text))
    has_personal = bool(PERSONAL_RE.search(text))
    has_delivery = bool(DELIVERY_RE.search(text))
    has_payment = bool(PAYMENT_RE.search(text))
    has_government = bool(GOV_RE.search(text))
    has_finance = bool(FINANCE_RE.search(text))
    has_gambling_spam = bool(GAMBLING_SPAM_RE.search(text))
    normal_delivery = bool(NORMAL_DELIVERY_RE.search(text)) and not has_url_hint

    if source_label == "1":
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "normal_or_social_comment",
            "confidence": "high",
            "decision": "use_as_negative_or_exclude",
            "reason": "일반 댓글/문장 성격이며 스미싱 행동 요구가 보이지 않음. SMS 도메인과 거리가 있어 학습 음성 예시로는 선택 사용 권장.",
        }

    if has_family and has_phone_problem and (has_money or has_gift or has_credential):
        review_type = "family_impersonation"
        if has_gift:
            review_type = "gift_card_scam"
        if has_credential:
            review_type = "credential_theft"
        return {
            "reviewer_label": "phishing",
            "reviewer_type": review_type,
            "confidence": "high",
            "decision": "fix_label_or_keep_phishing",
            "reason": "가족/지인 사칭, 휴대폰 고장, 금전/상품권/인증정보 요구가 결합됨.",
        }

    if has_credential and has_url_hint:
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "credential_theft",
            "confidence": "high",
            "decision": "fix_label_or_keep_phishing",
            "reason": "계정/로그인/인증 관련 표현과 URL 또는 링크 유도가 함께 나타남.",
        }

    if has_personal and (has_url_hint or has_money):
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "personal_information_theft",
            "confidence": "high",
            "decision": "fix_label_or_keep_phishing",
            "reason": "개인정보 또는 카드/신분증 정보 요구 정황이 있음.",
        }

    if has_government and has_url_hint:
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "government_impersonation",
            "confidence": "high",
            "decision": "fix_label_or_keep_phishing",
            "reason": "공공기관명과 URL/링크 유도가 함께 나타남.",
        }

    if has_finance and (has_url_hint or has_credential or has_money):
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "financial_institution_impersonation",
            "confidence": "medium",
            "decision": "fix_label_or_keep_phishing",
            "reason": "금융기관/대출/계정 정황과 링크 또는 민감 행동 요구가 결합됨.",
        }

    if has_delivery and has_url_hint:
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "delivery_impersonation",
            "confidence": "high",
            "decision": "fix_label_or_keep_phishing",
            "reason": "배송/택배 알림에 URL 확인 유도가 붙어 있음.",
        }

    if has_payment and has_url_hint:
        return {
            "reviewer_label": "phishing",
            "reviewer_type": "payment_notification_impersonation",
            "confidence": "medium",
            "decision": "fix_label_or_keep_phishing",
            "reason": "결제/승인/출금 알림과 URL 또는 링크 유도가 함께 나타남.",
        }

    if has_gambling_spam or ("spam_ad" in str(row.get("evidence_tags", ""))):
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "spam_ad",
            "confidence": "medium",
            "decision": "fix_type_or_keep_non_phishing",
            "reason": "도박/이벤트/쿠폰/가입 유도형 광고성 스팸으로 보이며 직접적인 인증정보 탈취 정황은 약함.",
        }

    if normal_delivery:
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "benign_delivery_notice",
            "confidence": "high",
            "decision": "keep_non_phishing",
            "reason": "정상 배송 완료/집하 안내 형식이며 외부 링크 유도가 없음.",
        }

    if has_url_hint:
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "benign_or_unverified_url",
            "confidence": "low",
            "decision": "manual_review_needed",
            "reason": "URL 또는 도메인처럼 보이는 문자열은 있으나 사칭/탈취 목적을 단정하기 어려움.",
        }

    if has_money and source_label == "2":
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "spam_ad",
            "confidence": "low",
            "decision": "manual_review_needed",
            "reason": "금전/혜택 표현은 있으나 사칭·탈취 목적이 명확하지 않아 광고성 또는 미확정으로 봄.",
        }

    if FLIGHT_RE.search(text):
        return {
            "reviewer_label": "non_phishing",
            "reviewer_type": "normal_message",
            "confidence": "high",
            "decision": "keep_non_phishing",
            "reason": "항공 탑승 안내형 정상 알림으로 보임.",
        }

    return {
        "reviewer_label": "non_phishing",
        "reviewer_type": "normal_message",
        "confidence": "medium" if source_label == "1" else "low",
        "decision": "manual_review_needed" if source_label == "2" else "keep_non_phishing",
        "reason": "강한 피싱 근거가 표본 텍스트에서 확인되지 않음.",
    }


def sample_review_rows(review: pd.DataFrame) -> pd.DataFrame:
    review = review.copy()
    review["current_type"] = review.apply(current_type, axis=1)
    chunks: list[pd.DataFrame] = []
    for source_label, group in review.groupby("source_label"):
        if source_label == "1":
            target = min(60, len(group))
            chunks.append(group.sample(n=target, random_state=20260708))
            continue
        if source_label == "3":
            for current in sorted(group["current_type"].unique()):
                subset = group[group["current_type"] == current]
                chunks.append(subset.sample(n=min(40, len(subset)), random_state=20260708))
            continue
        for current in sorted(group["current_type"].unique()):
            subset = group[group["current_type"] == current]
            if current in {"normal_message", "spam_ad", "benign_or_unverified_url"}:
                target = min(45, len(subset))
            else:
                target = min(25, len(subset))
            chunks.append(subset.sample(n=target, random_state=20260708))
    sampled = pd.concat(chunks, ignore_index=True)
    return sampled.drop_duplicates(subset=["id"]).reset_index(drop=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    review = pd.read_csv(PREPARED / "review_required.csv", encoding="utf-8-sig", dtype=str)
    sampled = sample_review_rows(review)
    rows: list[dict[str, Any]] = []
    summary_counter: Counter[tuple[str, str, str, str, str]] = Counter()
    mismatch_counter: Counter[tuple[str, str, str]] = Counter()

    for _, row in sampled.iterrows():
        result = review_row(row)
        cur_type = current_type(row)
        text = text_of(row)
        excerpt = text[:500] + ("..." if len(text) > 500 else "")
        output = {
            "id": row["id"],
            "source_label": row["source_label"],
            "current_label": row["label"],
            "current_type": cur_type,
            "reviewer_label": result["reviewer_label"],
            "reviewer_type": result["reviewer_type"],
            "confidence": result["confidence"],
            "decision": result["decision"],
            "reason": result["reason"],
            "evidence_tags": row.get("evidence_tags", ""),
            "masked_text_excerpt": excerpt,
        }
        rows.append(output)
        summary_counter[
            (
                output["source_label"],
                output["reviewer_label"],
                output["reviewer_type"],
                output["confidence"],
                output["decision"],
            )
        ] += 1
        if output["current_label"] != output["reviewer_label"] or output["current_type"] != output["reviewer_type"]:
            mismatch_counter[
                (output["source_label"], output["current_label"], output["current_type"])
            ] += 1

    fieldnames = [
        "id",
        "source_label",
        "current_label",
        "current_type",
        "reviewer_label",
        "reviewer_type",
        "confidence",
        "decision",
        "reason",
        "evidence_tags",
        "masked_text_excerpt",
    ]
    write_csv(REVIEW_SAMPLE_PATH, rows, fieldnames)

    summary = {
        "sample_rows": len(rows),
        "source_label_counts": dict(Counter(row["source_label"] for row in rows)),
        "reviewer_label_counts": dict(Counter(row["reviewer_label"] for row in rows)),
        "reviewer_type_counts": dict(Counter(row["reviewer_type"] for row in rows)),
        "decision_counts": dict(Counter(row["decision"] for row in rows)),
        "confidence_counts": dict(Counter(row["confidence"] for row in rows)),
        "current_review_mismatch_rows": sum(mismatch_counter.values()),
        "mismatch_by_current": {
            "|".join(key): count for key, count in mismatch_counter.most_common()
        },
    }
    REVIEW_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Needs Review Sample Audit",
        "",
        "`review_required.csv`에서 원본 라벨 의미가 불확실한 행을 층화 표본으로 검수했습니다.",
        "이 보고서는 최종 정답 라벨이 아니라 학습 전 사람이 우선 확인해야 할 방향을 제시합니다.",
        "",
        "## Sampling",
        "",
        f"- sampled_rows: {len(rows)}",
        "- method: `source_label × current_type` 층화 표본, 큰 그룹은 최대 45건, 작은 피싱 유형은 최대 25건",
        "- reviewed_file: `prepared_dataset/needs_review_sample_review.csv`",
        "",
        "## Summary",
        "",
        f"- reviewer_label_counts: {summary['reviewer_label_counts']}",
        f"- reviewer_type_counts: {summary['reviewer_type_counts']}",
        f"- decision_counts: {summary['decision_counts']}",
        f"- confidence_counts: {summary['confidence_counts']}",
        f"- current_review_mismatch_rows: {summary['current_review_mismatch_rows']}",
        "",
        "## Findings",
        "",
        "### source_label 1",
        "",
        "- 표본 대부분은 일반 댓글/사회적 문장입니다.",
        "- 스미싱 행동 요구가 없어 `non_phishing / normal_or_social_comment`로 보는 것이 타당합니다.",
        "- 다만 문자 메시지 도메인과 거리가 있어, 모델 학습에서는 일반 음성 예시로 소량만 쓰거나 제외하는 편이 안전합니다.",
        "",
        "### source_label 2",
        "",
        "- 한 가지 라벨로 통째 매핑하면 안 됩니다.",
        "- 가족 사칭, 인증정보 탈취, 배송/결제 사칭 같은 명확한 피싱도 있고, 도박/쿠폰/가입 유도형 광고성 스팸도 많습니다.",
        "- 현재 약지도에서 `normal_message`로 남은 일부 행은 실제로 obfuscated domain 또는 광고성 스팸인 경우가 있어 규칙 보강 대상입니다.",
        "- 권장: class 2는 `mixed_suspicious`로 취급하고, 규칙 기반 세부 유형 또는 수동 검수를 거쳐 학습 라벨을 확정합니다.",
        "",
        "### source_label 3",
        "",
        "- 정상 배송 알림과 URL 확인 유도형 배송 사칭이 명확히 나뉩니다.",
        "- 외부 링크가 없는 배송완료/집하 안내는 `non_phishing / benign_delivery_notice`로 유지합니다.",
        "- `확인: url: <URL>` 패턴이 있는 배송 알림은 `phishing / delivery_impersonation`로 유지하는 것이 타당합니다.",
        "",
        "## Recommended Label Policy",
        "",
        "| source_label | recommendation |",
        "| --- | --- |",
        "| 1 | `non_phishing`, preferably `normal_or_social_comment`; consider excluding most from SMS-specific SFT |",
        "| 2 | do not map wholesale; split into phishing subtypes, `spam_ad`, and manual review buckets |",
        "| 3 | split by URL/link evidence: no URL -> benign delivery, URL confirmation -> delivery phishing |",
        "",
        "## Next Actions",
        "",
        "1. Add stronger obfuscated-domain and gambling/ad spam detection for class 2.",
        "2. Promote high-confidence reviewed samples into a corrected label mapping file.",
        "3. Keep low-confidence class 2 rows out of the first training run or downweight them.",
        "4. Use `needs_review_sample_review.csv` as the first manual review worksheet.",
    ]
    REVIEW_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
