# Prepared Dataset Summary

이 정리본은 원본 메시지를 직접 재배포하지 않도록 `masked_text` 중심으로 생성했습니다.
라벨은 원본 라벨과 규칙 기반 태그를 결합한 약지도 결과이며, `needs_review=True` 행은 사람이 확인하는 것이 좋습니다.

## Source Rows
- KOR_phishing_data_raw.csv: 43209
- lgaidataset.csv: 19009
- SMSSmishCollection.txt: 5574

## Output Rows
- source_rows: 67792
- rows_after_sensitive_filter: 65942
- duplicate_removed_rows: 10122
- output_rows: 55820
- normal_message_sensitive_content_removed_rows: 1850
- known_bad_url_entries: 27687
- known_bad_url_matches_in_messages: 411
- needs_review_rows: 9063

## Label Counts
- phishing: 2143
- non_phishing: 53677

## Phishing Type Counts
- general_phishing: 528
- known_bad_url: 411
- delivery_impersonation: 299
- government_impersonation: 192
- link_phishing: 180
- payment_notification_impersonation: 123
- family_impersonation: 108
- financial_institution_impersonation: 108
- credential_theft: 97
- personal_information_theft: 35
- investment_loan_scam: 31
- gift_card_scam: 28
- malicious_app_install: 3

## Non-Phishing Type Counts
- normal_message: 49398
- benign_delivery_notice: 1868
- benign_or_unverified_url: 1098
- spam_ad: 858
- benign_financial_or_payment_notice: 455

## Sensitive Content Filter
- applied only to `non_phishing / normal_message` rows
- row text is not written for removed rows; only aggregate counts are reported
- political_content: 1793
- explicit_or_sexual_content: 61

## Files
- `clean_messages_all.csv`: 민감 normal message와 중복을 제거한 전체 정리본
- `clean_messages_dedup.csv`: `clean_messages_all.csv`와 동일한 중복 제거 정리본
- `review_required.csv`: 원본 라벨 의미가 불확실해 사람 검수가 필요한 행
- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 학습 분할
- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL
- `by_category/*.csv`: 피싱/비피싱 세부 유형별 파일
- `known_bad_urls.csv`: URL 보조 사전 정리본
- `reports/source_label_audit.csv`: 원본 라벨과 최종 분류의 교차 집계