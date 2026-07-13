from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from content_filters import normal_message_sensitive_content_tags

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
OUT = ROOT / "prepared_dataset"

PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]-?\d{3,4}-?\d{4}|0\d{1,2}-?\d{3,4}-?\d{4})(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)")
ACCOUNT_RE = re.compile(r"(?<!\d)\d{10,14}(?!\d)")
URL_RE = re.compile(
    r"(?i)(?:https?://|hxxps?://|www\.|[a-z0-9][a-z0-9.-]+\.[a-z]{2,})[^\s<>()]*"
)

RULES: dict[str, list[str]] = {
    "urgent_language": [
        r"급해",
        r"긴급",
        r"즉시",
        r"오늘\s*까지",
        r"마감",
        r"urgent",
        r"immediately",
    ],
    "money_transfer_request": [
        r"송금",
        r"입금",
        r"계좌",
        r"이체",
        r"보내줘",
        r"보내\s*주세요",
        r"만원",
        r"transfer",
        r"account",
    ],
    "gift_card_request": [
        r"상품권",
        r"문화상품권",
        r"구글\s*기프트",
        r"기프트\s*카드",
        r"gift\s*card",
    ],
    "credential_request": [
        r"인증\s*번호",
        r"비밀번호",
        r"본인\s*인증",
        r"otp",
        r"로그인",
        r"password",
        r"verify",
        r"verification",
    ],
    "personal_information_request": [
        r"주민",
        r"민증",
        r"신분증",
        r"카드\s*(앞|뒤|번호)",
        r"개인정보",
        r"ssn",
        r"personal\s*information",
    ],
    "remote_access_app_request": [
        r"팀뷰어",
        r"퀵\s*서포트",
        r"원격",
        r"앱\s*설치",
        r"설치\s*하세요",
        r"teamviewer",
        r"remote\s*access",
    ],
    "family_impersonation": [
        r"엄마",
        r"아빠",
        r"아들",
        r"딸",
        r"(?<![가-힣])형(?:아|이|은|한테|에게|도|이야|님)?(?![가-힣])",
        r"누나",
        r"동생",
        r"휴대폰.{0,12}(고장|분실|액정)",
        r"폰.{0,12}(고장|분실|액정)",
    ],
    "anti_phishing_warning": [
        r"(보이스\s*피싱|스미싱|피싱).{0,40}(사칭\s*주의|주의|예방|조심|신고)",
        r"(개인정보|계좌정보).{0,20}(안내하지\s*않|요구하지\s*않)",
        r"(문자|연락).{0,30}(받으시면|받으면).{0,30}(의심|신고|조심)",
        r"(모두|전부)\s*사기입니다",
    ],
    "financial_institution_impersonation": [
        r"은행",
        r"카드사",
        r"캐피탈",
        r"대출",
        r"금융",
        r"bank",
        r"loan",
        r"credit",
    ],
    "government_impersonation": [
        r"경찰청",
        r"검찰",
        r"국세청",
        r"관세청",
        r"건강보험",
        r"질병관리",
        r"정부",
        r"민원",
        r"court",
        r"tax",
        r"government",
    ],
    "delivery_impersonation": [
        r"택배",
        r"배송",
        r"통관",
        r"운송장",
        r"주소지",
        r"delivery",
        r"parcel",
        r"shipment",
    ],
    "payment_notification_impersonation": [
        r"결제",
        r"승인",
        r"출금",
        r"구매",
        r"취소",
        r"payment",
        r"charged",
        r"purchase",
    ],
    "loan_investment_lure": [
        r"대출",
        r"투자",
        r"수익",
        r"급등",
        r"종목",
        r"코인",
        r"loan",
        r"investment",
        r"profit",
    ],
    "gambling_ad": [
        r"카지노",
        r"토토",
        r"바카라",
        r"슬롯",
        r"릴게임",
        r"롤링",
        r"첫\s*충",
        r"casino",
        r"slot",
        r"betting",
    ],
    "spam_ad": [
        r"광고",
        r"무료",
        r"이벤트",
        r"쿠폰",
        r"할인",
        r"특가",
        r"수신\s*거부",
        r"무료\s*수신거부",
        r"promo",
        r"discount",
        r"coupon",
        r"costs?\s*\d+p(?:ence)?\s*/?\s*min",
        r"\d+p\s*(?:per|/)\s*min",
        r"txt\s+[a-z0-9 ]+\s+to\s+\d{4,6}",
        r"reply\s+(?:stop|unsubscribe)",
    ],
}

COMPILED_RULES = {
    tag: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for tag, patterns in RULES.items()
}

KNOWN_KOR_MAP = {"0": "non_phishing", "1": "phishing"}
KNOWN_SMS_MAP = {"ham": "non_phishing", "smish": "phishing"}

PHISHING_PRIORITY = [
    ("known_bad_url", "known_bad_url"),
    ("family_impersonation", "family_impersonation"),
    ("remote_access_app_request", "malicious_app_install"),
    ("credential_request", "credential_theft"),
    ("personal_information_request", "personal_information_theft"),
    ("government_impersonation", "government_impersonation"),
    ("financial_institution_impersonation", "financial_institution_impersonation"),
    ("delivery_impersonation", "delivery_impersonation"),
    ("payment_notification_impersonation", "payment_notification_impersonation"),
    ("loan_investment_lure", "investment_loan_scam"),
    ("gift_card_request", "gift_card_scam"),
    ("contains_url", "link_phishing"),
]


def normalize_url(value: str) -> str:
    cleaned = str(value).strip().strip("\"'<>.,);]")
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered.startswith("hxxps://"):
        lowered = "https://" + lowered[8:]
    elif lowered.startswith("hxxp://"):
        lowered = "http://" + lowered[7:]
    return lowered


def domain_from_url(value: str) -> str:
    normalized = normalize_url(value)
    if not normalized:
        return ""
    parse_target = normalized
    if "://" not in parse_target:
        parse_target = "http://" + parse_target
    try:
        parsed = urlparse(parse_target)
    except ValueError:
        return ""
    return parsed.netloc.lower().removeprefix("www.")


def extract_urls(text: str) -> list[str]:
    return [normalize_url(match.group(0)) for match in URL_RE.finditer(text)]


def clean_message_text(text: str) -> str:
    cleaned = str(text).replace("\u00a0", " ")
    cleaned = re.sub(r"[ \t]+(?=\r?\n|$)", "", cleaned)
    return cleaned.strip()


def mask_text(text: str, known_bad_urls: set[str], known_bad_domains: set[str]) -> str:
    def replace_url(match: re.Match[str]) -> str:
        url = normalize_url(match.group(0))
        domain = domain_from_url(url)
        if url in known_bad_urls or domain in known_bad_domains:
            return "<KNOWN_BAD_URL>"
        return "<URL>"

    masked = URL_RE.sub(replace_url, str(text))
    masked = EMAIL_RE.sub("<EMAIL>", masked)
    masked = RRN_RE.sub("<RRN>", masked)
    masked = CARD_RE.sub("<CARD>", masked)
    masked = PHONE_RE.sub("<PHONE>", masked)
    masked = ACCOUNT_RE.sub("<ACCOUNT>", masked)
    return masked


def normalize_text(text: str) -> str:
    lowered = str(text).lower()
    lowered = re.sub(r"\s+", " ", lowered).strip()
    lowered = re.sub(r"([!?.,~])\1{2,}", r"\1\1", lowered)
    return lowered


def group_hash(masked_text: str) -> str:
    normalized = normalize_text(masked_text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def load_known_bad_urls() -> tuple[set[str], set[str], list[dict[str, str]]]:
    urls: set[str] = set()
    rows: list[dict[str, str]] = []
    for path in DATASETS.glob("*.csv"):
        if path.name in {"KOR_phishing_data_raw.csv", "lgaidataset.csv", "top-1m.csv"}:
            continue
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        except UnicodeDecodeError:
            frame = pd.read_csv(path, encoding="cp949", dtype=str)
        url_columns = [
            column
            for column in frame.columns
            if any(keyword in str(column).lower() for keyword in ["url", "주소", "홈페이지"])
        ]
        for column in url_columns:
            for value in frame[column].dropna().astype(str):
                normalized = normalize_url(value)
                if normalized:
                    urls.add(normalized)
                    rows.append(
                        {
                            "source_file": path.name,
                            "source_column": str(column),
                            "url": normalized,
                            "domain": domain_from_url(normalized),
                        }
                    )
    domains = {row["domain"] for row in rows if row["domain"]}
    return urls, domains, rows


def tags_for_text(text: str, known_bad_urls: set[str], known_bad_domains: set[str]) -> list[str]:
    tags: set[str] = set()
    urls = extract_urls(text)
    if urls:
        tags.add("contains_url")
    if any(url in known_bad_urls or domain_from_url(url) in known_bad_domains for url in urls):
        tags.add("known_bad_url")
    for tag, regexes in COMPILED_RULES.items():
        if any(regex.search(text) for regex in regexes):
            tags.add(tag)

    if "family_impersonation" in tags:
        family_term = re.search(
            r"엄마|아빠|아들|딸|누나|동생|어머니|아버지|"
            r"(?<![가-힣])형(?:아|이|은|한테|에게|도|이야|님)?(?![가-힣])",
            text,
        )
        phone_problem = re.search(r"(휴대폰|핸드폰|폰).{0,12}(고장|분실|액정)", text)
        money_or_gift = "money_transfer_request" in tags or "gift_card_request" in tags
        if not ((family_term and phone_problem) or (family_term and money_or_gift)):
            tags.discard("family_impersonation")

    return sorted(tags)


def infer_phishing_type(tags: list[str], label: str) -> str:
    if label != "phishing":
        return "none"
    tag_set = set(tags)
    for tag, phishing_type in PHISHING_PRIORITY:
        if tag in tag_set:
            return phishing_type
    return "general_phishing"


def infer_non_phishing_type(tags: list[str], text: str) -> str:
    tag_set = set(tags)
    if "anti_phishing_warning" in tag_set:
        return "normal_message"
    if "spam_ad" in tag_set:
        return "spam_ad"
    if "payment_notification_impersonation" in tag_set or "financial_institution_impersonation" in tag_set:
        return "benign_financial_or_payment_notice"
    if "delivery_impersonation" in tag_set:
        return "benign_delivery_notice"
    if "contains_url" in tag_set:
        return "benign_or_unverified_url"
    if re.search(r"ham\b|hello|meeting|thanks", text, re.IGNORECASE):
        return "normal_message"
    return "normal_message"


def infer_label(
    source_file: str,
    source_label: str,
    tags: list[str],
) -> tuple[str, str, bool]:
    source_label = str(source_label)
    source_supervision = "unresolved"
    needs_review = False
    if source_file == "KOR_phishing_data_raw.csv":
        source_supervision = KNOWN_KOR_MAP.get(source_label, "unresolved")
    elif source_file == "SMSSmishCollection.txt":
        source_supervision = KNOWN_SMS_MAP.get(source_label, "unresolved")
    elif source_file == "lgaidataset.csv":
        needs_review = True

    strong_phishing_tags = {
        "known_bad_url",
        "family_impersonation",
        "gift_card_request",
        "credential_request",
        "personal_information_request",
        "remote_access_app_request",
    }
    moderate_phishing_tags = {
        "government_impersonation",
        "financial_institution_impersonation",
        "delivery_impersonation",
        "payment_notification_impersonation",
        "loan_investment_lure",
    }
    tag_set = set(tags)
    if "anti_phishing_warning" in tag_set and "known_bad_url" not in tag_set:
        return "non_phishing", source_supervision, needs_review
    if source_supervision == "phishing":
        return "phishing", source_supervision, needs_review
    if source_supervision == "non_phishing":
        return "non_phishing", source_supervision, needs_review
    if strong_phishing_tags & tag_set:
        return "phishing", source_supervision, needs_review
    if "contains_url" in tag_set and moderate_phishing_tags & tag_set:
        return "phishing", source_supervision, needs_review
    if "money_transfer_request" in tag_set and "urgent_language" in tag_set:
        return "phishing", source_supervision, needs_review
    return "non_phishing", source_supervision, needs_review


def risk_level(label: str, tags: list[str]) -> str:
    if label != "phishing":
        if "contains_url" in tags:
            return "low"
        return "low"
    if any(tag in tags for tag in ["known_bad_url", "credential_request", "personal_information_request"]):
        return "high"
    if any(tag in tags for tag in ["family_impersonation", "gift_card_request", "remote_access_app_request"]):
        return "high"
    return "medium"


def make_row(
    *,
    source_file: str,
    source_row: int,
    source_label: str,
    text: str,
    known_bad_urls: set[str],
    known_bad_domains: set[str],
) -> dict[str, object]:
    text = clean_message_text(text)
    urls = extract_urls(text)
    url_count = len(urls)
    text_without_urls = URL_RE.sub("<URL>", text)
    phone_count = len(PHONE_RE.findall(text_without_urls))
    tags = tags_for_text(text, known_bad_urls, known_bad_domains)
    label, source_supervision, needs_review = infer_label(source_file, source_label, tags)
    masked = mask_text(text, known_bad_urls, known_bad_domains)
    phishing_type = infer_phishing_type(tags, label)
    non_phishing_type = "none" if label == "phishing" else infer_non_phishing_type(tags, text)
    return {
        "id": f"{source_file}:{source_row}",
        "source_file": source_file,
        "source_row": source_row,
        "source_label": source_label,
        "source_supervision": source_supervision,
        "label": label,
        "phishing_type": phishing_type,
        "non_phishing_type": non_phishing_type,
        "risk_level": risk_level(label, tags),
        "masked_text": masked,
        "normalized_text": normalize_text(masked),
        "evidence_tags": "|".join(tags),
        "has_url": url_count > 0,
        "url_count": url_count,
        "has_phone": phone_count > 0,
        "phone_count": phone_count,
        "known_bad_url_match": "known_bad_url" in tags,
        "group_hash": group_hash(masked),
        "needs_review": needs_review,
    }


def load_message_rows(
    known_bad_urls: set[str],
    known_bad_domains: set[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for file_name in ["KOR_phishing_data_raw.csv", "lgaidataset.csv"]:
        frame = pd.read_csv(DATASETS / file_name, encoding="utf-8-sig", dtype=str)
        for idx, item in frame.iterrows():
            rows.append(
                make_row(
                    source_file=file_name,
                    source_row=int(idx),
                    source_label=str(item.get("class", "")),
                    text=str(item.get("content", "")),
                    known_bad_urls=known_bad_urls,
                    known_bad_domains=known_bad_domains,
                )
            )

    sms_path = DATASETS / "SMSSmishCollection.txt"
    with sms_path.open("r", encoding="utf-8-sig", errors="ignore") as file:
        for idx, line in enumerate(file):
            line = line.rstrip("\n")
            if "\t" in line:
                label, text = line.split("\t", 1)
            else:
                label, text = "unknown", line
            rows.append(
                make_row(
                    source_file="SMSSmishCollection.txt",
                    source_row=idx,
                    source_label=label,
                    text=text,
                    known_bad_urls=known_bad_urls,
                    known_bad_domains=known_bad_domains,
                )
            )
    return rows


def stable_split(group: str) -> str:
    value = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 80:
        return "train"
    if value < 90:
        return "validation"
    return "test"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sft_record(row: dict[str, object]) -> dict[str, object]:
    label = row["label"]
    phishing_type = row["phishing_type"]
    if label == "phishing":
        result_label = "위험"
        reason = f"피싱 유형: {phishing_type}, 근거 태그: {row['evidence_tags']}"
        action = "링크를 열거나 송금하지 말고, 공식 연락처로 직접 확인하세요."
    elif row["non_phishing_type"] == "spam_ad":
        result_label = "주의"
        reason = f"비피싱 유형: {row['non_phishing_type']}, 광고성 표현이 있습니다."
        action = "필요하지 않다면 차단하거나 수신거부 절차를 확인하세요."
    else:
        result_label = "안전"
        reason = f"비피싱 유형: {row['non_phishing_type']}, 강한 스미싱 근거가 확인되지 않았습니다."
        action = "발신자가 낯설거나 개인정보를 요구하면 추가 확인하세요."

    return {
        "instruction": "다음 문자 메시지가 스미싱인지 판단하고, 위험도와 대응 방법을 쉽게 설명하세요.",
        "input": row["masked_text"],
        "output": f"판정: {result_label}\n이유: {reason}\n대응 방법: {action}",
        "label": label,
        "phishing_type": phishing_type,
        "non_phishing_type": row["non_phishing_type"],
        "has_url": row["has_url"],
        "url_count": row["url_count"],
        "has_phone": row["has_phone"],
        "phone_count": row["phone_count"],
        "known_bad_url_match": row["known_bad_url_match"],
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(
    source_rows: list[dict[str, object]],
    retained_rows: list[dict[str, object]],
    dedup_rows: list[dict[str, object]],
    bad_url_rows: list[dict[str, str]],
    sensitive_removed_rows: list[dict[str, object]],
) -> None:
    report = OUT / "reports" / "dataset_summary.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    label_counts = Counter(str(row["label"]) for row in dedup_rows)
    phishing_counts = Counter(str(row["phishing_type"]) for row in dedup_rows if row["label"] == "phishing")
    non_counts = Counter(str(row["non_phishing_type"]) for row in dedup_rows if row["label"] != "phishing")
    source_counts = Counter(str(row["source_file"]) for row in source_rows)
    needs_review = sum(bool(row["needs_review"]) for row in dedup_rows)
    known_bad_matches = sum(bool(row["known_bad_url_match"]) for row in dedup_rows)
    duplicate_removed_rows = len(retained_rows) - len(dedup_rows)
    sensitive_removed_counts = Counter(
        tag
        for row in sensitive_removed_rows
        for tag in str(row["sensitive_content_tags"]).split("|")
        if tag
    )

    lines = [
        "# Prepared Dataset Summary",
        "",
        "이 정리본은 원본 메시지를 직접 재배포하지 않도록 `masked_text` 중심으로 생성했습니다.",
        "라벨은 원본 라벨과 규칙 기반 태그를 결합한 약지도 결과이며, "
        "`needs_review=True` 행은 사람이 확인하는 것이 좋습니다.",
        "",
        "## Source Rows",
    ]
    for source, count in source_counts.items():
        lines.append(f"- {source}: {count}")
    lines.extend(
        [
            "",
            "## Output Rows",
            f"- source_rows: {len(source_rows)}",
            f"- rows_after_sensitive_filter: {len(retained_rows)}",
            f"- duplicate_removed_rows: {duplicate_removed_rows}",
            f"- output_rows: {len(dedup_rows)}",
            f"- normal_message_sensitive_content_removed_rows: {len(sensitive_removed_rows)}",
            f"- known_bad_url_entries: {len(bad_url_rows)}",
            f"- known_bad_url_matches_in_messages: {known_bad_matches}",
            f"- needs_review_rows: {needs_review}",
            "",
            "## Label Counts",
        ]
    )
    for key, count in label_counts.items():
        lines.append(f"- {key}: {count}")
    lines.append("")
    lines.append("## Phishing Type Counts")
    for key, count in phishing_counts.most_common():
        lines.append(f"- {key}: {count}")
    lines.append("")
    lines.append("## Non-Phishing Type Counts")
    for key, count in non_counts.most_common():
        lines.append(f"- {key}: {count}")
    lines.append("")
    lines.append("## Sensitive Content Filter")
    lines.append("- applied only to `non_phishing / normal_message` rows")
    lines.append("- row text is not written for removed rows; only aggregate counts are reported")
    for key, count in sensitive_removed_counts.most_common():
        lines.append(f"- {key}: {count}")
    lines.append("")
    lines.extend(
        [
            "## Files",
            "- `clean_messages_all.csv`: 민감 normal message와 중복을 제거한 전체 정리본",
            "- `clean_messages_dedup.csv`: `clean_messages_all.csv`와 동일한 중복 제거 정리본",
            "- `review_required.csv`: 원본 라벨 의미가 불확실해 사람 검수가 필요한 행",
            "- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 학습 분할",
            "- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL",
            "- `by_category/*.csv`: 피싱/비피싱 세부 유형별 파일",
            "- `known_bad_urls.csv`: URL 보조 사전 정리본",
            "- `reports/source_label_audit.csv`: 원본 라벨과 최종 분류의 교차 집계",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")

    count_rows = [{"category": key, "count": count} for key, count in phishing_counts.items()]
    count_rows += [{"category": key, "count": count} for key, count in non_counts.items()]
    write_csv(OUT / "reports" / "category_counts.csv", count_rows)

    audit_counter: Counter[tuple[str, str, str, str, str]] = Counter()
    for row in dedup_rows:
        audit_counter[
            (
                str(row["source_file"]),
                str(row["source_label"]),
                str(row["source_supervision"]),
                str(row["label"]),
                str(row["phishing_type"] if row["label"] == "phishing" else row["non_phishing_type"]),
            )
        ] += 1
    audit_rows = [
        {
            "source_file": source_file,
            "source_label": source_label,
            "source_supervision": source_supervision,
            "final_label": final_label,
            "final_type": final_type,
            "count": count,
        }
        for (
            source_file,
            source_label,
            source_supervision,
            final_label,
            final_type,
        ), count in audit_counter.most_common()
    ]
    write_csv(OUT / "reports" / "source_label_audit.csv", audit_rows)

    sensitive_summary_rows = [
        {"sensitive_content_tag": key, "count": count}
        for key, count in sensitive_removed_counts.most_common()
    ]
    sensitive_summary_rows.insert(
        0,
        {
            "sensitive_content_tag": "any_sensitive_content",
            "count": len(sensitive_removed_rows),
        },
    )
    write_csv(OUT / "reports" / "sensitive_content_filter_counts.csv", sensitive_summary_rows)
    duplicate_summary_rows = [
        {"metric": "source_rows", "count": len(source_rows)},
        {"metric": "rows_after_sensitive_filter", "count": len(retained_rows)},
        {"metric": "duplicate_removed_rows", "count": duplicate_removed_rows},
        {"metric": "output_rows", "count": len(dedup_rows)},
    ]
    write_csv(OUT / "reports" / "duplicate_filter_counts.csv", duplicate_summary_rows)


def main() -> None:
    known_bad_urls, known_bad_domains, bad_url_rows = load_known_bad_urls()
    raw_rows = load_message_rows(known_bad_urls, known_bad_domains)
    rows: list[dict[str, object]] = []
    sensitive_removed_rows: list[dict[str, object]] = []
    for row in raw_rows:
        tags = normal_message_sensitive_content_tags(
            label=row["label"],
            non_phishing_type=row["non_phishing_type"],
            text=row["masked_text"],
        )
        if tags:
            removed = {
                "id": row["id"],
                "source_file": row["source_file"],
                "source_row": row["source_row"],
                "source_label": row["source_label"],
                "sensitive_content_tags": "|".join(tags),
            }
            sensitive_removed_rows.append(removed)
            continue
        rows.append(row)

    duplicate_counts = Counter(str(row["group_hash"]) for row in rows)
    for row in rows:
        row["duplicate_count"] = duplicate_counts[str(row["group_hash"])]
        row["split"] = stable_split(str(row["group_hash"]))

    seen: set[str] = set()
    dedup_rows: list[dict[str, object]] = []
    for row in rows:
        group = str(row["group_hash"])
        if group in seen:
            continue
        seen.add(group)
        dedup_rows.append(row)

    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "clean_messages_all.csv", dedup_rows)
    write_csv(OUT / "clean_messages_dedup.csv", dedup_rows)
    write_csv(OUT / "known_bad_urls.csv", bad_url_rows)
    write_csv(
        OUT / "review_required.csv",
        [row for row in dedup_rows if bool(row["needs_review"])],
    )

    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in dedup_rows:
        by_split[str(row["split"])].append(row)
    for split, split_rows in by_split.items():
        write_csv(OUT / "splits" / f"{split}.csv", split_rows)
        write_jsonl(OUT / "sft" / f"{split}.jsonl", [sft_record(row) for row in split_rows])

    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in dedup_rows:
        if row["label"] == "phishing":
            category = f"phishing_{row['phishing_type']}"
        else:
            category = f"non_phishing_{row['non_phishing_type']}"
        by_category[category].append(row)
    for category, category_rows in by_category.items():
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", category)
        write_csv(OUT / "by_category" / f"{safe_name}.csv", category_rows)

    write_report(raw_rows, rows, dedup_rows, bad_url_rows, sensitive_removed_rows)
    print(
        json.dumps(
            {
                "source_rows": len(raw_rows),
                "rows_after_sensitive_filter": len(rows),
                "duplicate_removed_rows": len(rows) - len(dedup_rows),
                "output_rows": len(dedup_rows),
                "normal_message_sensitive_content_removed_rows": len(sensitive_removed_rows),
                "bad_url_rows": len(bad_url_rows),
                "output_dir": str(OUT),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
