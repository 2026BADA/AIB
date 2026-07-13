# Manual Review Triage

자동 라벨 확정이 아니라 검토 순서와 권장 결정을 정리한 전수 triage입니다.
`confirm_then_include` 행도 검토 확인 전에는 현재 학습셋에 포함하지 않습니다.

- manual_review_rows: 5149

## Priority Counts
- P0: 309
- P1: 1164
- P2: 3676

## Triage Buckets
- low_signal: 3661
- suspicious_but_ambiguous: 1041
- known_bad_url_conflict: 305
- spam_or_gambling_candidate: 123
- out_of_domain_otp: 15
- strong_phishing_signal: 3
- impersonation_with_url: 1

## Suggested Actions
- manual_label_required: 4702
- security_review_required: 305
- confirm_then_include: 127
- exclude_from_korean_sms_sft: 15

## Review Order

1. `P0_queue.csv`: 악성 URL·원격 제어·사칭 URL을 먼저 확인
2. `P1_queue.csv`: 도박·광고성 스팸 후보와 모호한 링크·금전 요청을 확인
3. `P2_queue.csv`: 저신호 문장과 도메인 불일치 OTP를 마지막에 처리
