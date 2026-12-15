"""
[SecureScript02] Secure Script 2/3 -- Build
역할: interim/의 정제본을 최종 라벨로 확정하고(포함/수동검토/제외 판정),
      수동검토 대상은 같은 자리에서 우선순위(P0~P2)·유형 버킷까지 함께 매긴다.
출력 구조: processed/{버전}/ 폴더엔 학습용 jsonl 3개만 두고(basic과 동일한 평면 구조),
          검토·감사·부가자료는 전부 interim/ 밑에 둔다(SecureScript01의 정리본과 같은 위치).
관련 문서: README.md의 "Model Card: Secure 플러그인"

실행 위치: 로컬 (GPU 불필요)
입력: dataset/secure/interim/clean_messages_dedup.csv
출력: dataset/secure/processed/1.0/{train,valid,test}.jsonl, dataset.zip
      (개별 jsonl은 용량과 무관하게 재생성 대상이라 git 추적 제외, dataset.zip만 추적.
       basic과 동일 패턴 -- Runpod에서는 git pull 후 이 zip만 풀면 학습 입력이 갖춰진다),
      dataset/secure/interim/** (messages_all.csv, messages_train_ready.csv,
      manual_review_required.csv[우선순위·버킷 포함], excluded_from_training.csv,
      reviewed_adjustments.csv, splits/, by_category/, review_queues/, reports/)
이전 단계: SecureScript01 (Prepare)
다음 단계: SecureScript03 (Audit)
사용 모듈: SecureModule01 (ContentFilter), SecureModule02 (ReviewSampling)

사용법:
    python SecureScript02.py
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from collections import Counter
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from SecureModule01 import normal_message_sensitive_content_tags
from SecureModule02 import current_type, review_row

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))  # 리포지터리 루트
from aib import config  # noqa: E402
INTERIM = ROOT / "interim"
PROCESSED = config.data_dir("secure")  # processed/1.0/ (aib/config.py DATA_VERSION)
REPORTS = INTERIM / "reports"
QUEUE_DIR = INTERIM / "review_queues"

# split(내부 로직/interim 파일명은 "validation")과 basic(train.jsonl/valid.jsonl)를
# 통일하기 위해 processed/ 출력 파일명만 "valid"로 매핑한다.
PROCESSED_SPLIT_FILENAMES = {"train": "train", "validation": "valid", "test": "test"}

INCLUDE_DECISIONS = {
    "fix_label_or_keep_phishing",
    "fix_type_or_keep_non_phishing",
    "keep_non_phishing",
}

MESSAGE_COLUMNS = [
    "id",
    "source_file",
    "source_row",
    "source_label",
    "source_supervision",
    "label",
    "phishing_type",
    "non_phishing_type",
    "risk_level",
    "masked_text",
    "normalized_text",
    "evidence_tags",
    "has_url",
    "url_count",
    "has_phone",
    "phone_count",
    "known_bad_url_match",
    "group_hash",
    "duplicate_count",
    "split",
    "training_status",
    "review_status",
    "review_confidence",
    "review_decision",
    "review_reason",
    "review_recommended_label",
    "review_recommended_type",
    "training_exclusion_reason",
    "original_label",
    "original_type",
    "original_needs_review",
]

TRIAGE_COLUMNS = [
    "review_priority",
    "triage_bucket",
    "suggested_label",
    "suggested_type",
    "suggested_training_action",
    "triage_reason",
]

SFT_REQUIRED_KEYS = {
    "instruction",
    "input",
    "output",
    "label",
    "phishing_type",
    "non_phishing_type",
    "has_url",
    "url_count",
    "has_phone",
    "phone_count",
    "known_bad_url_match",
}

# --- Triage 규칙 (구 SecureScript03) -----------------------------------------------
# manual_review로 분류된 행에 한해, 사람이 어떤 순서로 확인할지 우선순위와
# 유형 버킷을 매긴다. Build가 라벨을 확정하는 같은 패스에서 함께 계산해
# 별도 단계/파일 없이 처리한다.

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


def triage_row(row: dict[str, Any]) -> dict[str, str]:
    text = str(row["masked_text"]).replace("\r", " ").replace("\n", " ")
    tags = {tag for tag in str(row["evidence_tags"]).split("|") if tag}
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
        review_type = "family_impersonation"
        return {
            "review_priority": "P0",
            "triage_bucket": "strong_phishing_signal",
            "suggested_label": "phishing",
            "suggested_type": review_type,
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


# ---------------------------------------------------------------------------


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or (list(rows[0].keys()) if rows else MESSAGE_COLUMNS)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def resolved_risk_level(label: str, phishing_type: str, non_phishing_type: str) -> str:
    if label != "phishing":
        if non_phishing_type == "spam_ad":
            return "low"
        return "low"
    if phishing_type in {
        "credential_theft",
        "personal_information_theft",
        "family_impersonation",
        "gift_card_scam",
        "government_impersonation",
        "known_bad_url",
        "malicious_app_install",
    }:
        return "high"
    return "medium"


def final_types(label: str, review_type: str) -> tuple[str, str]:
    if label == "phishing":
        return review_type, "none"
    return "none", review_type


def finalize_row(row: pd.Series) -> dict[str, Any]:
    original_label = str(row["label"])
    original_type = current_type(row)
    needs_review = bool_value(row["needs_review"])

    final_label = original_label
    final_phishing_type = str(row["phishing_type"])
    final_non_phishing_type = str(row["non_phishing_type"])
    review_status = "source_or_rule_confirmed"
    review_confidence = "high"
    review_decision = "not_needed"
    review_recommended_label = original_label
    review_recommended_type = original_type
    review_reason = "원본 라벨 또는 기존 규칙으로 충분히 명확해 최종 학습셋에 포함합니다."
    training_status = "include"
    training_exclusion_reason = ""

    if needs_review:
        reviewed = review_row(row)
        review_recommended_label = reviewed["reviewer_label"]
        review_recommended_type = reviewed["reviewer_type"]
        final_label = reviewed["reviewer_label"]
        final_phishing_type, final_non_phishing_type = final_types(
            final_label, reviewed["reviewer_type"]
        )
        review_confidence = reviewed["confidence"]
        review_decision = reviewed["decision"]
        review_reason = reviewed["reason"]

        if review_decision in INCLUDE_DECISIONS:
            review_status = "rule_reviewed"
            training_status = "include"
        elif review_decision == "use_as_negative_or_exclude":
            review_status = "reviewed_excluded"
            training_status = "exclude"
            training_exclusion_reason = "domain_mismatch_social_comment"
        else:
            review_status = "manual_review_required"
            training_status = "manual_review"
            training_exclusion_reason = "low_confidence_or_unverified_intent"

        if (
            training_status == "include"
            and final_label != "phishing"
            and "known_bad_url" in str(row.get("evidence_tags", ""))
        ):
            review_status = "manual_review_required"
            training_status = "manual_review"
            training_exclusion_reason = "known_bad_url_conflicts_with_non_phishing_label"
            review_reason = (
                f"{review_reason} known-bad URL 근거와 비피싱 결론이 충돌해 학습에서는 제외합니다."
            )

        if training_status == "manual_review":
            final_label = original_label
            final_phishing_type, final_non_phishing_type = final_types(
                original_label, original_type
            )

    risk_level = resolved_risk_level(final_label, final_phishing_type, final_non_phishing_type)
    output = {column: row.get(column, "") for column in row.index}
    output.update(
        {
            "label": final_label,
            "phishing_type": final_phishing_type,
            "non_phishing_type": final_non_phishing_type,
            "risk_level": risk_level,
            "training_status": training_status,
            "review_status": review_status,
            "review_confidence": review_confidence,
            "review_decision": review_decision,
            "review_reason": review_reason,
            "review_recommended_label": review_recommended_label,
            "review_recommended_type": review_recommended_type,
            "training_exclusion_reason": training_exclusion_reason,
            "original_label": original_label,
            "original_type": original_type,
            "original_needs_review": str(needs_review),
        }
    )
    return output


def sft_record(row: dict[str, Any]) -> dict[str, Any]:
    label = row["label"]
    phishing_type = row["phishing_type"]
    non_phishing_type = row["non_phishing_type"]
    if label == "phishing":
        result_label = "위험"
        reason = f"피싱 유형: {phishing_type}, 근거 태그: {row['evidence_tags']}"
        action = "링크를 열거나 송금하지 말고, 공식 연락처로 직접 확인하세요."
    elif non_phishing_type == "spam_ad":
        result_label = "주의"
        reason = "광고성 스팸 유형으로 분류되며, 직접적인 피싱 근거는 약합니다."
        action = "필요하지 않다면 차단하거나 수신거부 절차를 확인하세요."
    else:
        result_label = "안전"
        reason = f"비피싱 유형: {non_phishing_type}, 강한 스미싱 근거가 확인되지 않았습니다."
        action = "발신자가 낯설거나 개인정보를 요구하면 추가 확인하세요."

    return {
        "instruction": "다음 문자 메시지가 스미싱인지 판단하고, 위험도와 대응 방법을 쉽게 설명하세요.",
        "input": row["masked_text"],
        "output": f"판정: {result_label}\n이유: {reason}\n대응 방법: {action}",
        "label": label,
        "phishing_type": phishing_type,
        "non_phishing_type": non_phishing_type,
        "has_url": row["has_url"],
        "url_count": row["url_count"],
        "has_phone": row["has_phone"],
        "phone_count": row["phone_count"],
        "known_bad_url_match": row["known_bad_url_match"],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(sft_record(row), ensure_ascii=False) + "\n")


def count_jsonl(path: Path) -> tuple[int, int]:
    count = 0
    errors = 0
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            count += 1
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue
            if not SFT_REQUIRED_KEYS.issubset(item):
                errors += 1
    return count, errors


def reset_owned_outputs() -> None:
    """Build가 소유한 산출물만 초기화한다.

    interim/에는 SecureScript01의 정리본(clean_messages_*.csv 등)도 함께 있으므로
    interim/ 전체를 지우지 않고 Build가 생성하는 하위 폴더만 비운다.
    """
    if PROCESSED.exists():
        shutil.rmtree(PROCESSED)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    for owned_dir in [INTERIM / "by_category", INTERIM / "splits", QUEUE_DIR]:
        if owned_dir.exists():
            shutil.rmtree(owned_dir)
    REPORTS.mkdir(parents=True, exist_ok=True)


def split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_split = {"train": [], "validation": [], "test": []}
    for row in rows:
        by_split[str(row["split"])].append(row)
    return by_split


def label_type(row: dict[str, Any]) -> str:
    if row["label"] == "phishing":
        return str(row["phishing_type"])
    return str(row["non_phishing_type"])


def validate_outputs(
    source_row_count: int,
    sensitive_removed_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    train_ready: list[dict[str, Any]],
    manual_review: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
) -> dict[str, Any]:
    split_counts = Counter(str(row["split"]) for row in train_ready)
    label_counts = Counter(str(row["label"]) for row in train_ready)
    phishing_counts = Counter(
        str(row["phishing_type"]) for row in train_ready if row["label"] == "phishing"
    )
    non_phishing_counts = Counter(
        str(row["non_phishing_type"]) for row in train_ready if row["label"] != "phishing"
    )
    training_status_counts = Counter(str(row["training_status"]) for row in all_rows)
    review_decision_counts = Counter(str(row["review_decision"]) for row in all_rows)
    review_confidence_counts = Counter(str(row["review_confidence"]) for row in all_rows)
    sensitive_removed_counts = Counter(
        tag
        for row in sensitive_removed_rows
        for tag in str(row["sensitive_content_tags"]).split("|")
        if tag
    )

    label_type_errors = [
        row["id"]
        for row in all_rows
        if (row["label"] == "phishing" and row["phishing_type"] == "none")
        or (row["label"] == "phishing" and row["non_phishing_type"] != "none")
        or (row["label"] != "phishing" and row["phishing_type"] != "none")
        or (row["label"] != "phishing" and row["non_phishing_type"] == "none")
    ]
    low_confidence_included = [
        row["id"]
        for row in train_ready
        if row["review_confidence"] == "low" or row["review_decision"] == "manual_review_needed"
    ]
    source_label_1_included = [
        row["id"]
        for row in train_ready
        if str(row["source_file"]) == "lgaidataset.csv" and str(row["source_label"]) == "1"
    ]
    known_bad_url_non_phishing_included = [
        row["id"]
        for row in train_ready
        if row["label"] != "phishing" and "known_bad_url" in str(row["evidence_tags"])
    ]
    contact_feature_errors = [
        row["id"]
        for row in all_rows
        if bool_value(row["has_url"]) != (int(row["url_count"]) > 0)
        or bool_value(row["has_phone"]) != (int(row["phone_count"]) > 0)
    ]
    normal_message_sensitive_content_included = [
        row["id"]
        for row in train_ready
        if normal_message_sensitive_content_tags(
            label=row["label"],
            non_phishing_type=row["non_phishing_type"],
            text=row["masked_text"],
        )
    ]

    split_group_leaks = 0
    groups: dict[str, set[str]] = {}
    for row in train_ready:
        groups.setdefault(str(row["group_hash"]), set()).add(str(row["split"]))
    split_group_leaks = sum(1 for splits in groups.values() if len(splits) > 1)
    all_duplicate_group_hash_rows = len(all_rows) - len({row["group_hash"] for row in all_rows})

    jsonl_counts: dict[str, int] = {}
    jsonl_errors: dict[str, int] = {}
    for split in ["train", "validation", "test"]:
        count, errors = count_jsonl(PROCESSED / f"{PROCESSED_SPLIT_FILENAMES[split]}.jsonl")
        jsonl_counts[split] = count
        jsonl_errors[split] = errors

    corrected_rows = [
        row
        for row in all_rows
        if row["original_label"] != row["label"] or row["original_type"] != label_type(row)
    ]
    checks = {
        "passed": False,
        "source_rows": source_row_count,
        "normal_message_sensitive_content_deleted_rows": len(sensitive_removed_rows),
        "normal_message_sensitive_content_deleted_counts": dict(sensitive_removed_counts),
        "all_rows": len(all_rows),
        "training_ready_rows": len(train_ready),
        "manual_review_required_rows": len(manual_review),
        "excluded_rows": len(excluded),
        "corrected_label_or_type_rows": len(corrected_rows),
        "training_status_counts": dict(training_status_counts),
        "review_decision_counts": dict(review_decision_counts),
        "review_confidence_counts": dict(review_confidence_counts),
        "label_counts": dict(label_counts),
        "phishing_type_counts": dict(phishing_counts),
        "non_phishing_type_counts": dict(non_phishing_counts),
        "split_counts": dict(split_counts),
        "jsonl_counts": jsonl_counts,
        "jsonl_errors": jsonl_errors,
        "all_duplicate_group_hash_rows": all_duplicate_group_hash_rows,
        "duplicate_group_hash_rows": len(train_ready) - len({row["group_hash"] for row in train_ready}),
        "split_group_leaks": split_group_leaks,
        "label_type_error_count": len(label_type_errors),
        "low_confidence_included_count": len(low_confidence_included),
        "source_label_1_included_count": len(source_label_1_included),
        "known_bad_url_non_phishing_included_count": len(known_bad_url_non_phishing_included),
        "contact_feature_error_count": len(contact_feature_errors),
        "normal_message_sensitive_content_included_count": len(
            normal_message_sensitive_content_included
        ),
        "label_type_error_examples": label_type_errors[:20],
        "low_confidence_included_examples": low_confidence_included[:20],
        "source_label_1_included_examples": source_label_1_included[:20],
        "known_bad_url_non_phishing_included_examples": known_bad_url_non_phishing_included[:20],
        "contact_feature_error_examples": contact_feature_errors[:20],
        "normal_message_sensitive_content_included_examples": normal_message_sensitive_content_included[
            :20
        ],
    }
    checks["passed"] = all(
        [
            checks["source_rows"]
            == checks["all_rows"] + checks["normal_message_sensitive_content_deleted_rows"],
            checks["training_ready_rows"] + checks["manual_review_required_rows"] + checks["excluded_rows"]
            == checks["all_rows"],
            checks["all_duplicate_group_hash_rows"] == 0,
            checks["duplicate_group_hash_rows"] == 0,
            checks["split_group_leaks"] == 0,
            checks["label_type_error_count"] == 0,
            checks["low_confidence_included_count"] == 0,
            checks["source_label_1_included_count"] == 0,
            checks["known_bad_url_non_phishing_included_count"] == 0,
            checks["contact_feature_error_count"] == 0,
            checks["normal_message_sensitive_content_included_count"] == 0,
            checks["jsonl_counts"] == checks["split_counts"],
            all(value == 0 for value in checks["jsonl_errors"].values()),
        ]
    )
    return checks


def triage_summary(manual_review: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manual_review_rows": len(manual_review),
        "priority_counts": dict(sorted(Counter(row["review_priority"] for row in manual_review).items())),
        "bucket_counts": dict(Counter(row["triage_bucket"] for row in manual_review).most_common()),
        "suggested_action_counts": dict(
            Counter(row["suggested_training_action"] for row in manual_review).most_common()
        ),
        "suggested_label_counts": dict(
            Counter(row["suggested_label"] for row in manual_review).most_common()
        ),
        "source_label_counts": dict(
            Counter(row["source_label"] for row in manual_review).most_common()
        ),
        "triage_columns": TRIAGE_COLUMNS,
    }


def write_triage_reports(summary: dict[str, Any]) -> None:
    write_json(REPORTS / "manual_review_triage.json", summary)
    lines = [
        "# Manual Review Triage",
        "",
        "자동 라벨 확정이 아니라 검토 순서와 권장 결정을 정리한 전수 triage입니다.",
        "`confirm_then_include` 행도 검토 확인 전에는 현재 학습셋에 포함하지 않습니다.",
        "`interim/manual_review_required.csv`에 우선순위·버킷 컬럼이 이미 포함되어 있습니다.",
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
            "1. `review_queues/P0_queue.csv`: 악성 URL·원격 제어·사칭 URL을 먼저 확인",
            "2. `review_queues/P1_queue.csv`: 도박·광고성 스팸 후보와 모호한 링크·금전 요청을 확인",
            "3. `review_queues/P2_queue.csv`: 저신호 문장과 도메인 불일치 OTP를 마지막에 처리",
        ]
    )
    (REPORTS / "manual_review_triage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(
    checks: dict[str, Any],
    all_rows: list[dict[str, Any]],
    train_ready: list[dict[str, Any]],
    manual_review: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
) -> None:
    label_rows = [{"label": key, "count": value} for key, value in checks["label_counts"].items()]
    phishing_rows = [
        {"phishing_type": key, "count": value}
        for key, value in checks["phishing_type_counts"].items()
    ]
    non_phishing_rows = [
        {"non_phishing_type": key, "count": value}
        for key, value in checks["non_phishing_type_counts"].items()
    ]
    write_csv(REPORTS / "label_counts.csv", label_rows, ["label", "count"])
    write_csv(REPORTS / "phishing_type_counts.csv", phishing_rows, ["phishing_type", "count"])
    write_csv(REPORTS / "non_phishing_type_counts.csv", non_phishing_rows, ["non_phishing_type", "count"])

    transition_counts = Counter(
        (
            str(row["original_label"]),
            str(row["original_type"]),
            str(row["label"]),
            label_type(row),
            str(row["training_status"]),
        )
        for row in all_rows
    )
    transition_rows = [
        {
            "original_label": original_label,
            "original_type": original_type,
            "final_label": final_label,
            "final_type": final_type,
            "training_status": training_status,
            "count": count,
        }
        for (
            original_label,
            original_type,
            final_label,
            final_type,
            training_status,
        ), count in transition_counts.most_common()
    ]
    write_csv(
        REPORTS / "label_transition_counts.csv",
        transition_rows,
        [
            "original_label",
            "original_type",
            "final_label",
            "final_type",
            "training_status",
            "count",
        ],
    )

    lines = [
        "# Final Dataset Validation",
        "",
        "표본 검수에서 확인한 라벨 정책을 전체 `needs_review=True` 행에 확장 적용해",
        "파인튜닝에 바로 쓰기 어려운 행을 분리했습니다.",
        "",
        f"- passed: `{checks['passed']}`",
        f"- source_rows: {checks['source_rows']}",
        f"- normal_message_sensitive_content_deleted_rows: {checks['normal_message_sensitive_content_deleted_rows']}",
        f"- all_rows: {checks['all_rows']}",
        f"- training_ready_rows: {checks['training_ready_rows']}",
        f"- manual_review_required_rows: {checks['manual_review_required_rows']}",
        f"- excluded_rows: {checks['excluded_rows']}",
        f"- corrected_label_or_type_rows: {checks['corrected_label_or_type_rows']}",
        f"- all_duplicate_group_hash_rows: {checks['all_duplicate_group_hash_rows']}",
        f"- duplicate_group_hash_rows: {checks['duplicate_group_hash_rows']}",
        f"- split_group_leaks: {checks['split_group_leaks']}",
        f"- label_type_error_count: {checks['label_type_error_count']}",
        f"- low_confidence_included_count: {checks['low_confidence_included_count']}",
        f"- source_label_1_included_count: {checks['source_label_1_included_count']}",
        f"- known_bad_url_non_phishing_included_count: {checks['known_bad_url_non_phishing_included_count']}",
        f"- contact_feature_error_count: {checks['contact_feature_error_count']}",
        f"- normal_message_sensitive_content_included_count: {checks['normal_message_sensitive_content_included_count']}",
        "",
        "## Training Status",
    ]
    for key, count in checks["training_status_counts"].items():
        lines.append(f"- {key}: {count}")
    lines.extend(["", "## Normal Message Sensitive Content Filter"])
    lines.append("- applied only after final label/type resolution")
    lines.append("- deletion target: `non_phishing / normal_message`")
    if checks["normal_message_sensitive_content_deleted_counts"]:
        for key, count in checks["normal_message_sensitive_content_deleted_counts"].items():
            lines.append(f"- {key}: {count}")
    else:
        lines.append("- no additional normal_message sensitive rows found in prepared input")
    lines.extend(["", "## Label Counts"])
    for key, count in checks["label_counts"].items():
        lines.append(f"- {key}: {count}")
    lines.extend(["", "## Split Counts"])
    for key, count in checks["split_counts"].items():
        lines.append(f"- {key}: {count}")
    lines.extend(
        [
            "",
            "## Review Policy",
            "- manual review rows keep the base label/type in canonical fields; rule suggestions are stored in `review_recommended_label` and `review_recommended_type`",
        ]
    )
    lines.extend(
        [
            "- `fix_label_or_keep_phishing`, `fix_type_or_keep_non_phishing`, `keep_non_phishing`만 학습 포함",
            "- `manual_review_needed`는 `interim/manual_review_required.csv`로 격리(우선순위·버킷 포함)",
            "- `source_label=1`의 일반 댓글/사회문장 계열은 도메인 불일치로 학습 제외",
            "- `source_label=2`는 혼합 의심 라벨로 보고 세부 규칙이 확정한 행만 포함",
            "- `source_label=3`은 URL 유도 배송 사칭과 정상 배송 알림을 분리",
            "- known-bad URL과 비피싱 결론이 충돌하는 행은 수동 검토 대상으로 제외",
            "- URL과 전화번호 메시지는 보존하고 원문 값만 마스킹하며 존재 여부와 개수를 유지",
            "- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 삭제",
        ]
    )
    (REPORTS / "final_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(REPORTS / "final_validation.json", checks)

    card = [
        "# AIB Final Fine-Tuning Dataset",
        "",
        f"`processed/{config.DATA_VERSION['secure']}/`은 `interim/`의 약지도 결과를 표본 검수 정책으로 다시 정리한",
        "파인튜닝 기준 데이터셋입니다. 첫 학습에는 이 디렉터리의 `{train,valid,test}.jsonl`을",
        "사용합니다. 감사·검토·부가자료는 전부 `interim/` 밑에 있습니다.",
        "",
        "## Output Summary",
        "",
        f"- source_rows: {checks['source_rows']}",
        f"- normal_message_sensitive_content_deleted_rows: {checks['normal_message_sensitive_content_deleted_rows']}",
        f"- total_retained_rows: {checks['all_rows']}",
        f"- training_ready_rows: {checks['training_ready_rows']}",
        f"- phishing rows: {checks['label_counts'].get('phishing', 0)}",
        f"- non_phishing rows: {checks['label_counts'].get('non_phishing', 0)}",
        f"- manual_review_required_rows: {checks['manual_review_required_rows']}",
        f"- excluded_rows: {checks['excluded_rows']}",
        f"- corrected_label_or_type_rows: {checks['corrected_label_or_type_rows']}",
        "",
        "## Main Files",
        "",
        "- manual review rows keep the base label/type; review suggestions are separate in `review_recommended_label` and `review_recommended_type`",
        "- `train.jsonl`, `valid.jsonl`, `test.jsonl`: instruction 튜닝용 JSONL (실제 학습 입력)",
        "- `dataset.zip`: 위 3개 jsonl의 압축본. git에는 이 zip만 추적되므로 Runpod에서는",
        "  `git pull` 후 이를 풀어 사용한다(개별 jsonl 자체는 재생성 대상이라 추적 제외).",
        "- `interim/messages_train_ready.csv`: 학습 포함 확정 행",
        "- `interim/manual_review_required.csv`: 낮은 신뢰도 또는 의도 불명 행 (우선순위·버킷 포함)",
        "- `interim/review_queues/P0_queue.csv` 등: 우선순위별 검토 큐",
        "- `interim/excluded_from_training.csv`: 문자 도메인과 거리가 있어 학습 제외한 행",
        "- `interim/splits/train.csv`, `validation.csv`, `test.csv`: 그룹 해시 기반 분할 (CSV 감사용)",
        "- `interim/by_category/*.csv`: 최종 라벨/유형별 CSV",
        "- `interim/reports/final_validation.md`: 검증 결과와 적용 정책",
        "- `interim/reports/comprehensive_audit.md`: 전체 파일 간 교차 검증 결과 (SecureScript03 생성)",
        "",
        "## Label Policy",
        "",
        "- 피싱 라벨은 사칭/탈취/URL 유도 같은 행동 근거가 명확한 경우에만 유지합니다.",
        "- 광고성 스팸은 `non_phishing / spam_ad`로 분리해 위험 판정과 혼동하지 않습니다.",
        "- URL만 있고 사칭/탈취 목적이 불명확한 행은 수동 검토 대상으로 제외했습니다.",
        "- 일반 댓글/사회문장 계열은 비피싱이더라도 SMS 파인튜닝 음성 예시로는 제외했습니다.",
        "- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 삭제했습니다.",
        "- URL과 전화번호가 포함된 메시지는 삭제하지 않고 마스킹된 신호로 보존했습니다.",
        "",
        "## Validation",
        "",
        f"- validation passed: `{checks['passed']}`",
        f"- split_group_leaks: {checks['split_group_leaks']}",
        f"- all_duplicate_group_hash_rows: {checks['all_duplicate_group_hash_rows']}",
        f"- duplicate_group_hash_rows: {checks['duplicate_group_hash_rows']}",
        f"- low_confidence_included_count: {checks['low_confidence_included_count']}",
        f"- known_bad_url_non_phishing_included_count: {checks['known_bad_url_non_phishing_included_count']}",
        f"- contact_feature_error_count: {checks['contact_feature_error_count']}",
        f"- normal_message_sensitive_content_included_count: {checks['normal_message_sensitive_content_included_count']}",
        f"- jsonl_errors: {checks['jsonl_errors']}",
    ]
    (INTERIM / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")


def main() -> None:
    prepared = read_csv(INTERIM / "clean_messages_dedup.csv")
    reset_owned_outputs()

    finalized_source_rows: list[dict[str, Any]] = []
    sensitive_removed_rows: list[dict[str, Any]] = []
    for _, row in prepared.iterrows():
        finalized = finalize_row(row)
        tags = normal_message_sensitive_content_tags(
            label=finalized["label"],
            non_phishing_type=finalized["non_phishing_type"],
            text=finalized["masked_text"],
        )
        if tags:
            sensitive_removed_rows.append(
                {
                    "id": finalized["id"],
                    "source_file": finalized["source_file"],
                    "source_row": finalized["source_row"],
                    "source_label": finalized["source_label"],
                    "sensitive_content_tags": "|".join(tags),
                }
            )
            continue
        finalized_source_rows.append(finalized)

    all_rows = finalized_source_rows
    train_ready = [row for row in all_rows if row["training_status"] == "include"]
    manual_review = [row for row in all_rows if row["training_status"] == "manual_review"]
    excluded = [row for row in all_rows if row["training_status"] == "exclude"]

    for row in manual_review:
        row.update(triage_row(row))
    manual_review.sort(key=lambda row: (row["review_priority"], row["triage_bucket"], row["id"]))

    write_csv(INTERIM / "messages_all.csv", all_rows, MESSAGE_COLUMNS)
    write_csv(INTERIM / "messages_train_ready.csv", train_ready, MESSAGE_COLUMNS)
    write_csv(INTERIM / "manual_review_required.csv", manual_review, MESSAGE_COLUMNS + TRIAGE_COLUMNS)
    write_csv(INTERIM / "excluded_from_training.csv", excluded, MESSAGE_COLUMNS)

    for priority in ["P0", "P1", "P2"]:
        write_csv(
            QUEUE_DIR / f"{priority}_queue.csv",
            [row for row in manual_review if row["review_priority"] == priority],
            MESSAGE_COLUMNS + TRIAGE_COLUMNS,
        )
    buckets = sorted({row["triage_bucket"] for row in manual_review})
    for bucket in buckets:
        write_csv(
            QUEUE_DIR / f"bucket_{bucket}.csv",
            [row for row in manual_review if row["triage_bucket"] == bucket],
            MESSAGE_COLUMNS + TRIAGE_COLUMNS,
        )

    adjustments = [
        row
        for row in all_rows
        if row["original_label"] != row["label"]
        or row["original_type"] != label_type(row)
        or row["training_status"] != "include"
    ]
    write_csv(INTERIM / "reviewed_adjustments.csv", adjustments, MESSAGE_COLUMNS)

    for split, rows in split_rows(train_ready).items():
        write_csv(INTERIM / "splits" / f"{split}.csv", rows, MESSAGE_COLUMNS)
        write_jsonl(PROCESSED / f"{PROCESSED_SPLIT_FILENAMES[split]}.jsonl", rows)

    # basic과 동일하게 개별 jsonl 대신 압축본(dataset.zip)만 git으로 추적한다
    # (일관성 목적 -- secure의 jsonl은 100MB 미만이라 용량 제약 때문은 아니다).
    with zipfile.ZipFile(PROCESSED / "dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for split in ["train", "validation", "test"]:
            filename = f"{PROCESSED_SPLIT_FILENAMES[split]}.jsonl"
            zf.write(PROCESSED / filename, arcname=filename)

    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in train_ready:
        prefix = "phishing" if row["label"] == "phishing" else "non_phishing"
        category = f"{prefix}_{label_type(row)}"
        by_category.setdefault(category, []).append(row)
    for category, rows in sorted(by_category.items()):
        write_csv(INTERIM / "by_category" / f"{category}.csv", rows, MESSAGE_COLUMNS)

    checks = validate_outputs(
        len(prepared),
        sensitive_removed_rows,
        all_rows,
        train_ready,
        manual_review,
        excluded,
    )
    write_reports(checks, all_rows, train_ready, manual_review, excluded)
    write_triage_reports(triage_summary(manual_review))

    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
