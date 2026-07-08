# Final Dataset Validation

표본 검수에서 확인한 라벨 정책을 전체 `needs_review=True` 행에 확장 적용해
파인튜닝에 바로 쓰기 어려운 행을 분리했습니다.

- passed: `True`
- all_rows: 57268
- training_ready_rows: 51997
- manual_review_required_rows: 5154
- excluded_rows: 117
- corrected_label_or_type_rows: 5330
- duplicate_group_hash_rows: 0
- split_group_leaks: 0
- label_type_error_count: 0
- low_confidence_included_count: 0
- source_label_1_included_count: 0
- known_bad_url_non_phishing_included_count: 0

## Training Status
- include: 51997
- manual_review: 5154
- exclude: 117

## Label Counts
- phishing: 2270
- non_phishing: 49727

## Split Counts
- train: 41623
- validation: 5180
- test: 5194

## Review Policy
- `fix_label_or_keep_phishing`, `fix_type_or_keep_non_phishing`, `keep_non_phishing`만 학습 포함
- `manual_review_needed`는 `manual_review_required.csv`로 격리
- `source_label=1`의 일반 댓글/사회문장 계열은 도메인 불일치로 학습 제외
- `source_label=2`는 혼합 의심 라벨로 보고 세부 규칙이 확정한 행만 포함
- `source_label=3`은 URL 유도 배송 사칭과 정상 배송 알림을 분리
- known-bad URL과 비피싱 결론이 충돌하는 행은 수동 검토 대상으로 제외
