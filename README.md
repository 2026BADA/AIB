# 에이브(AIB)

> 이 문서는 정비 중이라 잠정적으로 닫아 두었습니다.
> 이전 문서는 `git show f445963:README.md`로 볼 수 있습니다. 실제 코드와 다른 서술이 있으니 참고만 하십시오.

각 스크립트의 맨 위 주석에 입력·출력·실행 방법이 적혀 있습니다.

| 순서 | 스크립트 | 위치 |
|---|---|---|
| 1 | `dataset/basic/scripts/BasicScript01.py` 데이터 구축 | 로컬 |
| 2 | `eval/EvalScript01.py` 고정 평가셋 구축 (한 번만) | 로컬 |
| 3 | `ops/smoke.py` 학습 전 점검 | Runpod |
| 4 | `dataset/basic/scripts/BasicScript02.py` 학습 → `BasicScript03.py` 병합 | Runpod |
| 5 | `eval/EvalScript02.py` 평가 | Runpod |
| 6 | `dataset/secure/scripts/SecureScript01~03.py` 데이터 → `SecureScript04~05.py` 학습·병합 | 로컬 → Runpod |

공용 설정과 프롬프트는 `aib/`에, 학습 환경의 버전 고정은 `ops/train_requirements.txt`에 있습니다.
