from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from content_filters import normal_message_sensitive_content_tags
from review_needs_review_samples import current_type, review_row

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
PREPARED = ROOT / "prepared_dataset"
FINAL = ROOT / "final_dataset"
REPORTS = FINAL / "reports"
URL_REPUTATION = FINAL / "url_reputation"
MAX_TRUSTED_CANDIDATES = 10_000

INCLUDE_DECISIONS = {
    "fix_label_or_keep_phishing",
    "fix_type_or_keep_non_phishing",
    "keep_non_phishing",
}

FINAL_COLUMNS = [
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

STRONG_PHISHING_EVIDENCE = {
    "known_bad_url",
    "credential_request",
    "personal_information_request",
    "family_impersonation",
    "gift_card_request",
    "remote_access_app_request",
}
MIN_EVALUABLE_TYPE_ROWS = 10
REQUIRED_SPLITS = ("train", "validation", "test")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or (list(rows[0].keys()) if rows else FINAL_COLUMNS)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_url_reputation_lists() -> dict[str, int]:
    known_bad = read_csv(PREPARED / "known_bad_urls.csv")
    untrusted: dict[str, dict[str, Any]] = {}
    for _, row in known_bad.iterrows():
        url = str(row["url"]).strip().lower()
        if not url:
            continue
        item = untrusted.setdefault(
            url,
            {
                "url": url,
                "domain": str(row["domain"]).strip().lower(),
                "source_files": set(),
                "source_columns": set(),
            },
        )
        item["source_files"].add(str(row["source_file"]))
        item["source_columns"].add(str(row["source_column"]))

    untrusted_rows = [
        {
            "url": item["url"],
            "domain": item["domain"],
            "source_files": "|".join(sorted(item["source_files"])),
            "source_columns": "|".join(sorted(item["source_columns"])),
            "reputation": "known_untrusted",
        }
        for item in sorted(untrusted.values(), key=lambda value: value["url"])
    ]
    write_csv(
        URL_REPUTATION / "known_untrusted_urls.csv",
        untrusted_rows,
        ["url", "domain", "source_files", "source_columns", "reputation"],
    )

    untrusted_domains = {row["domain"] for row in untrusted_rows if row["domain"]}
    trusted_path = URL_REPUTATION / "trusted_candidate_domains.csv"
    trusted_path.parent.mkdir(parents=True, exist_ok=True)
    seen_domains: set[str] = set()
    trusted_count = 0
    overlap_removed = 0
    with (DATASETS / "top-1m.csv").open("r", encoding="utf-8-sig", newline="") as source:
        with trusted_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=["source_rank", "domain", "reputation", "source_file"],
            )
            writer.writeheader()
            for values in csv.reader(source):
                if trusted_count >= MAX_TRUSTED_CANDIDATES:
                    break
                if len(values) < 2:
                    continue
                source_rank, domain = values[:2]
                normalized = domain.strip().lower().rstrip(".")
                if not normalized or normalized in seen_domains:
                    continue
                seen_domains.add(normalized)
                if normalized in untrusted_domains:
                    overlap_removed += 1
                    continue
                writer.writerow(
                    {
                        "source_rank": source_rank,
                        "domain": normalized,
                        "reputation": "trusted_candidate",
                        "source_file": "top-1m.csv",
                    }
                )
                trusted_count += 1

    readme = [
        "# URL Reputation Lists",
        "",
        "- `trusted_candidate_domains.csv`: `datasets/top-1m.csv` 기반 상위 도메인 후보 목록",
        "- `known_untrusted_urls.csv`: KISA 피싱 URL과 불법 스팸 URL의 정규화·중복 제거 통합 목록",
        "",
        "## Important",
        "",
        "`trusted_candidate`는 인기도 기반 후보이며 절대적인 안전 보증이나 allowlist가 아닙니다.",
        f"원천 전체를 신뢰 처리하지 않고 상위 {MAX_TRUSTED_CANDIDATES:,}개 후보로 제한했습니다.",
        "실제 차단·허용 판단에는 최신 위협 인텔리전스, 인증서, 리디렉션, 경로 단위 검증을 함께 사용해야 합니다.",
        "위험 목록과 도메인이 정확히 일치하는 후보는 신뢰 후보에서 제외했습니다.",
        "",
        f"- trusted_candidate_domains: {trusted_count}",
        f"- known_untrusted_urls: {len(untrusted_rows)}",
        f"- exact_domain_overlaps_removed: {overlap_removed}",
    ]
    (URL_REPUTATION / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return {
        "trusted_candidate_domains": trusted_count,
        "known_untrusted_urls": len(untrusted_rows),
        "exact_domain_overlaps_removed": overlap_removed,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def row_evidence_tags(row: dict[str, Any]) -> set[str]:
    return {tag for tag in str(row.get("evidence_tags", "")).split("|") if tag}


def is_anti_phishing_warning(row: dict[str, Any]) -> bool:
    tags = row_evidence_tags(row)
    return "anti_phishing_warning" in tags and "known_bad_url" not in tags


def is_ad_only_phishing(row: dict[str, Any]) -> bool:
    tags = row_evidence_tags(row)
    baseline = (
        row.get("label") == "phishing"
        and "spam_ad" in tags
        and not bool_value(row.get("has_url", False))
        and not bool_value(row.get("known_bad_url_match", False))
        and not bool(tags & STRONG_PHISHING_EVIDENCE)
    )
    if not baseline:
        return False
    if row.get("source_file") == "SMSSmishCollection.txt":
        return True
    return "gambling_ad" in tags


def apply_semantic_correction(row: dict[str, Any]) -> None:
    correction_reason = ""
    corrected_type = ""
    if is_anti_phishing_warning(row):
        corrected_type = "normal_message"
        correction_reason = (
            "피싱 행위 유도가 아니라 사칭 주의·예방 또는 개인정보 보호 안내로 확인되어 "
            "비피싱 정상 메시지로 재분류함."
        )
    elif is_ad_only_phishing(row):
        corrected_type = "spam_ad"
        correction_reason = (
            "광고 신호는 명확하지만 URL·known-bad·인증정보·개인정보·가족사칭·원격앱 "
            "근거가 없어 광고성 스팸으로 재분류함."
        )

    if not corrected_type:
        return

    row.update(
        {
            "label": "non_phishing",
            "phishing_type": "none",
            "non_phishing_type": corrected_type,
            "risk_level": "low",
            "review_status": "semantic_rule_corrected",
            "review_confidence": "high",
            "review_decision": "fix_type_or_keep_non_phishing",
            "review_reason": correction_reason,
            "review_recommended_label": "non_phishing",
            "review_recommended_type": corrected_type,
            "_semantic_correction": True,
        }
    )


def consolidate_sparse_phishing_types(rows: list[dict[str, Any]]) -> None:
    counts = Counter(
        str(row["phishing_type"])
        for row in rows
        if row["training_status"] == "include" and row["label"] == "phishing"
    )
    sparse_types = {
        phishing_type
        for phishing_type, count in counts.items()
        if phishing_type != "general_phishing" and count < MIN_EVALUABLE_TYPE_ROWS
    }
    for row in rows:
        if (
            row["training_status"] != "include"
            or row["label"] != "phishing"
            or row["phishing_type"] not in sparse_types
        ):
            continue
        old_type = str(row["phishing_type"])
        row["phishing_type"] = "general_phishing"
        row["risk_level"] = resolved_risk_level("phishing", "general_phishing", "none")
        row["review_reason"] = (
            f"{row['review_reason']} 유형 '{old_type}'은 학습 가능 표본이 "
            f"{counts[old_type]}개뿐이어서 평가 가능한 최소 표본 수 "
            f"{MIN_EVALUABLE_TYPE_ROWS}개를 충족하지 못해 general_phishing으로 통합함."
        ).strip()
        row["_taxonomy_consolidated"] = True


def ensure_phishing_type_split_coverage(rows: list[dict[str, Any]]) -> None:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["label"] == "phishing":
            by_type.setdefault(str(row["phishing_type"]), []).append(row)

    for type_rows in by_type.values():
        if len(type_rows) < MIN_EVALUABLE_TYPE_ROWS:
            continue
        split_counts = Counter(str(row["split"]) for row in type_rows)
        for target_split in REQUIRED_SPLITS:
            if split_counts[target_split] > 0:
                continue
            donor_splits = sorted(
                (split for split, count in split_counts.items() if count > 1),
                key=lambda split: (-split_counts[split], split),
            )
            if not donor_splits:
                continue
            donor_split = donor_splits[0]
            candidate = min(
                (row for row in type_rows if row["split"] == donor_split),
                key=lambda row: (str(row["group_hash"]), str(row["id"])),
            )
            candidate["split"] = target_split
            candidate["_split_adjusted"] = True
            split_counts[donor_split] -= 1
            split_counts[target_split] += 1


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


def reset_output_dir() -> None:
    if FINAL.exists():
        shutil.rmtree(FINAL)
    FINAL.mkdir(parents=True, exist_ok=True)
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
    url_reputation_counts: dict[str, int],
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
    anti_phishing_warning_included = [
        row["id"]
        for row in train_ready
        if row["label"] == "phishing" and is_anti_phishing_warning(row)
    ]
    ad_only_phishing_included = [row["id"] for row in train_ready if is_ad_only_phishing(row)]
    phishing_type_split_counts: dict[str, dict[str, int]] = {}
    for phishing_type in sorted(phishing_counts):
        phishing_type_split_counts[phishing_type] = {
            split: sum(
                1
                for row in train_ready
                if row["label"] == "phishing"
                and row["phishing_type"] == phishing_type
                and row["split"] == split
            )
            for split in REQUIRED_SPLITS
        }
    sparse_phishing_types = {
        phishing_type: count
        for phishing_type, count in phishing_counts.items()
        if phishing_type != "general_phishing" and count < MIN_EVALUABLE_TYPE_ROWS
    }
    phishing_type_split_gaps = {
        phishing_type: [split for split, count in counts.items() if count == 0]
        for phishing_type, counts in phishing_type_split_counts.items()
        if any(count == 0 for count in counts.values())
    }

    split_group_leaks = 0
    groups: dict[str, set[str]] = {}
    for row in train_ready:
        groups.setdefault(str(row["group_hash"]), set()).add(str(row["split"]))
    split_group_leaks = sum(1 for splits in groups.values() if len(splits) > 1)
    all_duplicate_group_hash_rows = len(all_rows) - len({row["group_hash"] for row in all_rows})

    jsonl_counts: dict[str, int] = {}
    jsonl_errors: dict[str, int] = {}
    for split in ["train", "validation", "test"]:
        count, errors = count_jsonl(FINAL / "sft" / f"{split}.jsonl")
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
        "url_reputation_counts": url_reputation_counts,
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
        "semantic_correction_count": sum(
            bool(row.get("_semantic_correction")) for row in all_rows
        ),
        "taxonomy_consolidation_count": sum(
            bool(row.get("_taxonomy_consolidated")) for row in all_rows
        ),
        "split_adjustment_count": sum(bool(row.get("_split_adjusted")) for row in train_ready),
        "anti_phishing_warning_included_count": len(anti_phishing_warning_included),
        "ad_only_phishing_included_count": len(ad_only_phishing_included),
        "sparse_phishing_types": sparse_phishing_types,
        "phishing_type_split_counts": phishing_type_split_counts,
        "phishing_type_split_gaps": phishing_type_split_gaps,
        "label_type_error_examples": label_type_errors[:20],
        "low_confidence_included_examples": low_confidence_included[:20],
        "source_label_1_included_examples": source_label_1_included[:20],
        "known_bad_url_non_phishing_included_examples": known_bad_url_non_phishing_included[:20],
        "contact_feature_error_examples": contact_feature_errors[:20],
        "normal_message_sensitive_content_included_examples": normal_message_sensitive_content_included[
            :20
        ],
        "anti_phishing_warning_included_examples": anti_phishing_warning_included[:20],
        "ad_only_phishing_included_examples": ad_only_phishing_included[:20],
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
            checks["anti_phishing_warning_included_count"] == 0,
            checks["ad_only_phishing_included_count"] == 0,
            not checks["sparse_phishing_types"],
            not checks["phishing_type_split_gaps"],
            checks["jsonl_counts"] == checks["split_counts"],
            all(value == 0 for value in checks["jsonl_errors"].values()),
        ]
    )
    return checks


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
        f"- trusted_candidate_domains: {checks['url_reputation_counts']['trusted_candidate_domains']}",
        f"- known_untrusted_urls: {checks['url_reputation_counts']['known_untrusted_urls']}",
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
        f"- semantic_correction_count: {checks['semantic_correction_count']}",
        f"- taxonomy_consolidation_count: {checks['taxonomy_consolidation_count']}",
        f"- split_adjustment_count: {checks['split_adjustment_count']}",
        f"- anti_phishing_warning_included_count: {checks['anti_phishing_warning_included_count']}",
        f"- ad_only_phishing_included_count: {checks['ad_only_phishing_included_count']}",
        f"- sparse_phishing_types: {checks['sparse_phishing_types']}",
        f"- phishing_type_split_gaps: {checks['phishing_type_split_gaps']}",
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
            "- `manual_review_needed`는 `manual_review_required.csv`로 격리",
            "- `source_label=1`의 일반 댓글/사회문장 계열은 도메인 불일치로 학습 제외",
            "- `source_label=2`는 혼합 의심 라벨로 보고 세부 규칙이 확정한 행만 포함",
            "- `source_label=3`은 URL 유도 배송 사칭과 정상 배송 알림을 분리",
            "- known-bad URL과 비피싱 결론이 충돌하는 행은 수동 검토 대상으로 제외",
            "- URL과 전화번호 메시지는 보존하고 원문 값만 마스킹하며 존재 여부와 개수를 유지",
            "- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 삭제",
            "- 피싱 예방 안내와 직접 탈취 근거가 없는 광고성 스팸은 비피싱으로 교정",
            "- 10개 미만 희소 피싱 유형은 general_phishing으로 통합하고 각 유형을 세 분할에 배치",
        ]
    )
    (REPORTS / "final_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(REPORTS / "final_validation.json", checks)

    card = [
        "# AIB Final Fine-Tuning Dataset",
        "",
        "`final_dataset/`은 `prepared_dataset/`의 약지도 결과를 표본 검수 정책으로 다시 정리한",
        "파인튜닝 기준 데이터셋입니다. 첫 학습에는 이 디렉터리의 `sft/*.jsonl`을 사용합니다.",
        "",
        "## Output Summary",
        "",
        f"- source_rows: {checks['source_rows']}",
        f"- trusted_candidate_domains: {checks['url_reputation_counts']['trusted_candidate_domains']}",
        f"- known_untrusted_urls: {checks['url_reputation_counts']['known_untrusted_urls']}",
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
        "- `final_messages_train_ready.csv`: 학습 포함 확정 행",
        "- `manual_review_required.csv`: 낮은 신뢰도 또는 의도 불명 행",
        "- `excluded_from_training.csv`: 문자 도메인과 거리가 있어 학습 제외한 행",
        "- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 그룹 해시 기반 분할 후 피싱 유형별 최소 평가 커버리지 보정",
        "- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL",
        "- `by_category/*.csv`: 최종 라벨/유형별 CSV",
        "- `reports/final_validation.md`: 검증 결과와 적용 정책",
        "- `reports/comprehensive_audit.md`: 전체 파일 간 교차 검증 결과",
        "- `url_reputation/trusted_candidate_domains.csv`: top-1m 상위 10,000개 기반 신뢰 후보 도메인",
        "- `url_reputation/known_untrusted_urls.csv`: 피싱·불법 스팸 위험 URL 통합 목록",
        "",
        "## Label Policy",
        "",
        "- 피싱 라벨은 사칭/탈취/URL 유도 같은 행동 근거가 명확한 경우에만 유지합니다.",
        "- 광고성 스팸은 `non_phishing / spam_ad`로 분리해 위험 판정과 혼동하지 않습니다.",
        "- 피싱 예방·사칭 주의 안내는 공격 메시지가 아니므로 `non_phishing / normal_message`로 분리합니다.",
        "- 표본이 10개 미만인 피싱 하위 유형은 합성·복제하지 않고 `general_phishing`으로 통합합니다.",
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
        f"- anti_phishing_warning_included_count: {checks['anti_phishing_warning_included_count']}",
        f"- ad_only_phishing_included_count: {checks['ad_only_phishing_included_count']}",
        f"- phishing_type_split_gaps: {checks['phishing_type_split_gaps']}",
        f"- jsonl_errors: {checks['jsonl_errors']}",
    ]
    (FINAL / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")


def file_manifest() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(FINAL.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        rows.append(
            {
                "path": path.relative_to(FINAL).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def main() -> None:
    prepared = read_csv(PREPARED / "clean_messages_dedup.csv")
    reset_output_dir()
    url_reputation_counts = write_url_reputation_lists()

    finalized_source_rows: list[dict[str, Any]] = []
    sensitive_removed_rows: list[dict[str, Any]] = []
    for _, row in prepared.iterrows():
        finalized = finalize_row(row)
        apply_semantic_correction(finalized)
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
    consolidate_sparse_phishing_types(all_rows)
    train_ready = [row for row in all_rows if row["training_status"] == "include"]
    manual_review = [row for row in all_rows if row["training_status"] == "manual_review"]
    excluded = [row for row in all_rows if row["training_status"] == "exclude"]
    ensure_phishing_type_split_coverage(train_ready)

    write_csv(FINAL / "final_messages_all.csv", all_rows, FINAL_COLUMNS)
    write_csv(FINAL / "final_messages_train_ready.csv", train_ready, FINAL_COLUMNS)
    write_csv(FINAL / "manual_review_required.csv", manual_review, FINAL_COLUMNS)
    write_csv(FINAL / "excluded_from_training.csv", excluded, FINAL_COLUMNS)

    adjustments = [
        row
        for row in all_rows
        if row["original_label"] != row["label"]
        or row["original_type"] != label_type(row)
        or row["training_status"] != "include"
    ]
    write_csv(FINAL / "reviewed_adjustments.csv", adjustments, FINAL_COLUMNS)

    for split, rows in split_rows(train_ready).items():
        write_csv(FINAL / "splits" / f"{split}.csv", rows, FINAL_COLUMNS)
        write_jsonl(FINAL / "sft" / f"{split}.jsonl", rows)

    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in train_ready:
        prefix = "phishing" if row["label"] == "phishing" else "non_phishing"
        category = f"{prefix}_{label_type(row)}"
        by_category.setdefault(category, []).append(row)
    for category, rows in sorted(by_category.items()):
        write_csv(FINAL / "by_category" / f"{category}.csv", rows, FINAL_COLUMNS)

    checks = validate_outputs(
        len(prepared),
        url_reputation_counts,
        sensitive_removed_rows,
        all_rows,
        train_ready,
        manual_review,
        excluded,
    )
    write_reports(checks, all_rows, train_ready, manual_review, excluded)
    manifest = {
        "name": "aib-final-fine-tuning-dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/build_final_dataset.py",
        "prepared_source": "prepared_dataset/clean_messages_dedup.csv",
        "validation_passed": checks["passed"],
        "url_reputation_counts": url_reputation_counts,
        "counts": {
            "source_rows": checks["source_rows"],
            "normal_message_sensitive_content_deleted_rows": checks[
                "normal_message_sensitive_content_deleted_rows"
            ],
            "all_rows": checks["all_rows"],
            "training_ready_rows": checks["training_ready_rows"],
            "manual_review_required_rows": checks["manual_review_required_rows"],
            "excluded_rows": checks["excluded_rows"],
            "label_counts": checks["label_counts"],
            "split_counts": checks["split_counts"],
        },
        "files": file_manifest(),
    }
    write_json(FINAL / "manifest.json", manifest)

    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
