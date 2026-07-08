# Needs Review Sample Audit

`review_required.csv`에서 원본 라벨 의미가 불확실한 행을 층화 표본으로 검수했습니다.
이 보고서는 최종 정답 라벨이 아니라 학습 전 사람이 우선 확인해야 할 방향을 제시합니다.

## Sampling

- sampled_rows: 550
- method: `source_label × current_type` 층화 표본, 큰 그룹은 최대 45건, 작은 피싱 유형은 최대 25건
- reviewed_file: `prepared_dataset/needs_review_sample_review.csv`

## Summary

- reviewer_label_counts: {'non_phishing': 339, 'phishing': 211}
- reviewer_type_counts: {'normal_or_social_comment': 60, 'normal_message': 21, 'spam_ad': 96, 'delivery_impersonation': 67, 'payment_notification_impersonation': 45, 'financial_institution_impersonation': 57, 'benign_or_unverified_url': 131, 'credential_theft': 20, 'gift_card_scam': 6, 'personal_information_theft': 15, 'government_impersonation': 1, 'benign_delivery_notice': 31}
- decision_counts: {'use_as_negative_or_exclude': 60, 'manual_review_needed': 159, 'fix_label_or_keep_phishing': 211, 'fix_type_or_keep_non_phishing': 89, 'keep_non_phishing': 31}
- confidence_counts: {'high': 200, 'low': 159, 'medium': 191}
- current_review_mismatch_rows: 297

## Findings

### source_label 1

- 표본 대부분은 일반 댓글/사회적 문장입니다.
- 스미싱 행동 요구가 없어 `non_phishing / normal_or_social_comment`로 보는 것이 타당합니다.
- 다만 문자 메시지 도메인과 거리가 있어, 모델 학습에서는 일반 음성 예시로 소량만 쓰거나 제외하는 편이 안전합니다.

### source_label 2

- 한 가지 라벨로 통째 매핑하면 안 됩니다.
- 가족 사칭, 인증정보 탈취, 배송/결제 사칭 같은 명확한 피싱도 있고, 도박/쿠폰/가입 유도형 광고성 스팸도 많습니다.
- 현재 약지도에서 `normal_message`로 남은 일부 행은 실제로 obfuscated domain 또는 광고성 스팸인 경우가 있어 규칙 보강 대상입니다.
- 권장: class 2는 `mixed_suspicious`로 취급하고, 규칙 기반 세부 유형 또는 수동 검수를 거쳐 학습 라벨을 확정합니다.

### source_label 3

- 정상 배송 알림과 URL 확인 유도형 배송 사칭이 명확히 나뉩니다.
- 외부 링크가 없는 배송완료/집하 안내는 `non_phishing / benign_delivery_notice`로 유지합니다.
- `확인: url: <URL>` 패턴이 있는 배송 알림은 `phishing / delivery_impersonation`로 유지하는 것이 타당합니다.

## Recommended Label Policy

| source_label | recommendation |
| --- | --- |
| 1 | `non_phishing`, preferably `normal_or_social_comment`; consider excluding most from SMS-specific SFT |
| 2 | do not map wholesale; split into phishing subtypes, `spam_ad`, and manual review buckets |
| 3 | split by URL/link evidence: no URL -> benign delivery, URL confirmation -> delivery phishing |

## Next Actions

1. Add stronger obfuscated-domain and gambling/ad spam detection for class 2.
2. Promote high-confidence reviewed samples into a corrected label mapping file.
3. Keep low-confidence class 2 rows out of the first training run or downweight them.
4. Use `needs_review_sample_review.csv` as the first manual review worksheet.
