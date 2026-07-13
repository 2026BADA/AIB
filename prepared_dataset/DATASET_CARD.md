# AIB Security Prepared Dataset

이 데이터셋은 `datasets/`의 원본 문자/URL 데이터를 전처리해 만든 스미싱 탐지 파인튜닝용 정리본입니다. 원문 직접 노출을 줄이기 위해 `masked_text` 중심으로 사용합니다.

## Intended Use

- EXAONE 기반 스미싱 탐지 LoRA/QLoRA 파인튜닝
- 피싱 유형별 샘플 검토
- URL 룩업 결과와 텍스트 위험 신호를 결합한 보조 판정 실험

## Source Files

- `datasets/KOR_phishing_data_raw.csv`
- `datasets/lgaidataset.csv`
- `datasets/SMSSmishCollection.txt`
- `datasets/*URL*.csv` URL 보조 사전

## Output Summary

- all_rows: 55820
- deduplicated_rows: 55820
- normal message sensitive content removed rows: 1850
- duplicate removed rows: 10122
- phishing rows: 2143
- non_phishing rows: 53677
- review_required_rows: 9063
- known_bad_url_rows: 27687

## Main Files

- `clean_messages_dedup.csv`: 학습/분석에 우선 사용할 중복 제거 정리본
- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 그룹 해시 기반 분할
- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL
- `by_category/*.csv`: 피싱/비피싱 세부 유형별 분리 파일
- `review_required.csv`: 라벨 의미가 불확실해 사람 검수가 필요한 행
- `known_bad_urls.csv`: URL 룩업용 보조 사전
- `reports/sensitive_content_filter_counts.csv`: normal message 정치/선정성 삭제 집계
- `reports/duplicate_filter_counts.csv`: 중복 제거 집계

## Schema

| column | meaning |
| --- | --- |
| `label` | `phishing` 또는 `non_phishing` |
| `phishing_type` | 피싱일 때 세부 유형, 아니면 `none` |
| `non_phishing_type` | 비피싱일 때 세부 유형, 아니면 `none` |
| `risk_level` | `low`, `medium`, `high` |
| `masked_text` | 개인정보/URL을 플레이스홀더로 치환한 텍스트 |
| `evidence_tags` | 규칙 기반 위험 신호 태그 |
| `has_url`, `url_count` | URL 원문은 마스킹하고 존재 여부와 개수만 보존 |
| `has_phone`, `phone_count` | 전화번호 원문은 마스킹하고 존재 여부와 개수만 보존 |
| `group_hash` | 중복 제거와 split 누수 방지를 위한 해시 |
| `needs_review` | 사람이 확인해야 하는 약지도 행 여부 |

## Validation

- validation passed: `True`
- split_group_leaks: 0
- duplicate_group_hash_rows: 0
- remaining email/phone/url prefixes: 0/0/0
- jsonl_errors: {'train': 0, 'validation': 0, 'test': 0}
- URL/phone feature mismatch rows: 0/0

## Caveats

- `lgaidataset.csv`의 원본 class 의미는 확정하지 않았으므로 해당 행 상당수는 `needs_review=True`로 남겼습니다.
- 피싱 유형은 규칙 기반 약지도 결과이며 최종 정답 라벨이 아닙니다.
- 학습 전 `review_required.csv`에서 최소 표본 검수를 권장합니다.
- 악성 URL에는 네트워크 요청을 보내지 않고 문자열 룩업만 수행했습니다.
- URL과 전화번호가 포함된 메시지는 삭제하지 않고 원문 값만 플레이스홀더로 치환합니다.
- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 제외했습니다.
