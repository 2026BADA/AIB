"""
[SECUS03] Security Script 3/4 -- Triage
역할: manual_review_required.csv를 우선순위(P0~P2)·유형별 버킷으로 분류
관련 문서: README.md 섹션 5-(1)

실행 위치: 로컬 (GPU 불필요)
입력: dataset/security/processed/manual_review_required.csv
출력: dataset/security/processed/review_queues/
이전 단계: SECUS02 (Build)
다음 단계: SECUS04 (Audit)

사용법:
    python SECUS03.py
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "processed"
REPORTS = FINAL / "reports"
QUEUE_DIR = FINAL / "review_queues"

FAMILY_RE = re.compile(r"엄마|아빠|아들|딸|어머니|아버지|형|누나|동생")
MONEY_RE = re.compile(r"송금|입금|계좌|이체|만원|충전|대출|투자|수익|출금")
REMOTE_RE = re.compile(r"팀뷰어|teamviewer|퀵\s*서포트|원격|remote\s*access", re.IGNORECASE)
GAMBLING_RE = re.compile(
    r"카지노|카지|바카라|슬롯|토토|파워볼|롤링|환전|배팅|배당|bet|casino|slot",
    re.IGNORECASE,
)
PROMO_RE = re.compile(r"가입|이벤트|쿠폰|보너스|치킨|피자|기프티콘|프로모션|무료", re.IGNORECASE)
OBFUSCATED_DOMAIN_RE = re.compile(
    r"(?:[a-z0-9ⓐ-ⓩ①-⑨._-]{2,}\s*[.]\s*(?:com|net|kr)|[a-z0-9]{2,}\s*닷컴)",
    re.IGNORECASE,
)
KOREAN_RE = re.compile(r"[가-힣]")
URL_OR_BAD_URL_RE = re.compile(r"<(?:KNOWN_BAD_)?URL>")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def text_of(row: pd.Series) -> str:
    return str(row["masked_text"]).replace("\r", " ").replace("\n", " ")


def tags_of(row: pd.Series) -> set[str]:
    return {tag for tag in str(row["evidence_tags"]).split("|") if tag}


def triage_row(row: pd.Series) -> dict[str, str]:
    text = text_of(row)
    tags = tags_of(row)
    has_url = bool_value(row["has_url"]) or bool(URL_OR_BAD_URL_RE.search(text))
    has_family_money = bool(FAMILY_RE.search(text)) and bool(MONEY_RE.search(text))
    has_remote_access = bool(REMOTE_RE.search(text)) or "remote_access_app_request" in tags
    has_gambling = bool(GAMBLING_RE.search(text))
    has_promo = bool(PROMO_RE.search(text))
    has_obfuscated_domain = bool(OBFUSCATED_DOMAIN_RE.search(text))
    foreign_otp = (
        "credential_request" in tags
        and not KOREAN_RE.search(text)
        and not has_url
        and not bool(MONEY_RE.search(text))
    )

    if has_remote_access:
        return {
            "review_priority": "P0",
            "triage_bucket": "strong_phishing_signal",
            "suggested_label": "phishing",
            "suggested_type": "malicious_app_install",
            "suggested_training_action": "confirm_then_include",
            "triage_reason": "원격 제어 또는 TeamViewer 설치·접속 유도가 확인됨.",
        }
    if has_family_money:
        return {
            "review_priority": "P0",
            "triage_bucket": "strong_phishing_signal",
            "suggested_label": "phishing",
            "suggested_type": "family_impersonation",
            "suggested_training_action": "confirm_then_include",
            "triage_reason": "가족 호칭과 금전·이체 요청이 함께 나타남.",
        }
    if "known_bad_url" in tags:
        return {
            "review_priority": "P0",
            "triage_bucket": "known_bad_url_conflict",
            "suggested_label": "unresolved",
            "suggested_type": "known_bad_url_or_spam",
            "suggested_training_action": "security_review_required",
            "triage_reason": "known-bad URL 근거가 있으나 피싱과 불법·광고성 스팸을 구분해야 함.",
        }
    if has_url and (
        {"delivery_impersonation", "payment_notification_impersonation", "government_impersonation", "financial_institution_impersonation"}
        & tags
    ):
        return {
            "review_priority": "P0",
            "triage_bucket": "impersonation_with_url",
            "suggested_label": "phishing",
            "suggested_type": "verify_impersonation_type",
            "suggested_training_action": "confirm_then_include",
            "triage_reason": "기관·배송·결제 사칭 신호와 URL이 함께 나타남.",
        }
    if foreign_otp:
        return {
            "review_priority": "P2",
            "triage_bucket": "out_of_domain_otp",
            "suggested_label": "non_phishing",
            "suggested_type": "out_of_domain_otp",
            "suggested_training_action": "exclude_from_korean_sms_sft",
            "triage_reason": "금전·링크 유도 없는 외국어 일회용 인증 코드로 한국어 스미싱 SFT 도메인과 거리가 있음.",
        }
    if has_gambling or (has_obfuscated_domain and has_promo):
        return {
            "review_priority": "P1",
            "triage_bucket": "spam_or_gambling_candidate",
            "suggested_label": "non_phishing",
            "suggested_type": "spam_ad",
            "suggested_training_action": "confirm_then_include",
            "triage_reason": "도박·가입·쿠폰·프로모션 또는 난독화 도메인 기반 광고성 패턴이 보임.",
        }
    if has_url or tags & {"money_transfer_request", "loan_investment_lure", "gift_card_request", "credential_request"}:
        return {
            "review_priority": "P1",
            "triage_bucket": "suspicious_but_ambiguous",
            "suggested_label": "unresolved",
            "suggested_type": "manual_classification",
            "suggested_training_action": "manual_label_required",
            "triage_reason": "링크 또는 금전·인증·투자 신호는 있으나 단일 규칙으로 피싱을 확정하기 어려움.",
        }
    return {
        "review_priority": "P2",
        "triage_bucket": "low_signal",
        "suggested_label": "unresolved",
        "suggested_type": "manual_classification",
        "suggested_training_action": "manual_label_required",
        "triage_reason": "강한 피싱·광고·도메인 신호가 부족해 원문 맥락 검토가 필요함.",
    }


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    manual = read_csv(FINAL / "manual_review_required.csv")
    triage = pd.DataFrame([triage_row(row) for _, row in manual.iterrows()])
    result = pd.concat([manual.reset_index(drop=True), triage], axis=1)
    result = result.sort_values(
        ["review_priority", "triage_bucket", "id"], kind="stable"
    ).reset_index(drop=True)

    write_csv(FINAL / "manual_review_triage.csv", result)
    for priority in ["P0", "P1", "P2"]:
        write_csv(QUEUE_DIR / f"{priority}_queue.csv", result[result["review_priority"] == priority])
    for bucket, frame in result.groupby("triage_bucket", sort=True):
        write_csv(QUEUE_DIR / f"bucket_{bucket}.csv", frame)

    summary = {
        "manual_review_rows": len(result),
        "priority_counts": result["review_priority"].value_counts().sort_index().to_dict(),
        "bucket_counts": result["triage_bucket"].value_counts().to_dict(),
        "suggested_action_counts": result["suggested_training_action"].value_counts().to_dict(),
        "suggested_label_counts": result["suggested_label"].value_counts().to_dict(),
        "source_label_counts": result["source_label"].value_counts().to_dict(),
        "triage_columns": [
            "review_priority",
            "triage_bucket",
            "suggested_label",
            "suggested_type",
            "suggested_training_action",
            "triage_reason",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "manual_review_triage.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Manual Review Triage",
        "",
        "자동 라벨 확정이 아니라 검토 순서와 권장 결정을 정리한 전수 triage입니다.",
        "`confirm_then_include` 행도 검토 확인 전에는 현재 학습셋에 포함하지 않습니다.",
        "",
        f"- manual_review_rows: {summary['manual_review_rows']}",
        "",
        "## Priority Counts",
    ]
    for key, value in summary["priority_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Triage Buckets"])
    for key, value in summary["bucket_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Suggested Actions"])
    for key, value in summary["suggested_action_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Review Order",
            "",
            "1. `P0_queue.csv`: 악성 URL·원격 제어·사칭 URL을 먼저 확인",
            "2. `P1_queue.csv`: 도박·광고성 스팸 후보와 모호한 링크·금전 요청을 확인",
            "3. `P2_queue.csv`: 저신호 문장과 도메인 불일치 OTP를 마지막에 처리",
        ]
    )
    (REPORTS / "manual_review_triage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
