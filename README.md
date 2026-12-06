# qadam

AdamW의 옵티마이저 상태(m, v)를 4비트로 압축하는 qadam 실험 (torch만 사용, CUDA).
4/4비트, 블록 스케일 64, v 로그 눈금 8옥타브, m 눈금 (k/top)^2 → 상태 1.125 bytes/param (AdamW 8).

- 25M 모델 (enwik8): AdamW와 동등 (−0.003 bits/byte)
- 85M 모델 (enwik8): AdamW 대비 +0.018 bits/byte. 알려진 한계
  - v 5비트 변형: +0.0096 bits/byte, 1.25 bytes/param

## 구성
- `train.py`: 학습 스크립트 하나 (옵션은 `python train.py -h`)
- `results*.md`: 실험별 결과표 (`results_scale.md`, `results_scale2.md`가 25M/85M 비교)
- `runs*/`: 실험별 JSON·로그와 재현 스크립트

## 재현
`runs_opt/run_opt.sh`, `runs_opt2/run_opt2.sh`, `runs_opt3/run_opt3.sh`, `runs_scale/run_scale.sh`,
`runs_scale2/run_scale2.sh` 참고. enwik8은 `data/enwik8`로 자동 다운로드된다 (git에는 포함하지 않음).
