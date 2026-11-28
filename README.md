# a2-1-ai-math-foundations

각 장을 실행하면 손으로 확인할 수 있는 계산이 먼저 나옵니다. 원 위의 점을 옮기고, 기울기를 재고, 가중치와 손실의 관계를 확인한 뒤, 확률을 횟수로 해석합니다. [다섯 장 학습 가이드](docs/study_guide.md)의 각 장에서 같은 계산을 따라가고, ‘미션에서 더 확인할 것’을 펼쳐 필수 실험과 수식 유도를 볼 수 있습니다.

**숫자가 왜 그렇게 나왔는지 자세히 보려면** [1~5장 전체 해설](docs/five_chapters.md)을 여세요. 원 위의 점 하나, 사진의 픽셀 하나, 신경망의 가중치 하나를 직접 따라가며 코드와 연결할 수 있습니다.

**발표용 자료**는 [실행 결과](outputs/summary.md) 맨 위에 있습니다. 필수 실험 다섯 장은 모두 `python run_all.py`로 실행합니다. 별도의 선택 연습인 [가중치 한 걸음](docs/integer_weights.md)에서는 한 회귀 문제로 2~4장의 원리를 이어서 계산할 수 있습니다.

## 처음 실행할 때 💻

압축을 풀고 `run_all.py`가 보이는 폴더를 VS Code에서 여세요. Python 3.12를 권장합니다. 프로젝트 가상환경을 이미 쓰고 있다면 활성화한 뒤 공통 명령부터 실행하세요.

**macOS · zsh에서 uv를 쓰는 경우**

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
```

Python 3.12를 직접 설치하셨다면 첫 줄로 `python3.12 -m venv .venv`를 사용하세요.

**Windows · Git Bash**

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
```

**공통 명령**

```bash
python -m pip install -r requirements.txt
python run_all.py
```

각 단계에서 **이번에 계산한 숫자 한 줄**과 `PASS`가 출력됩니다. 터미널 실행에 직접 필요한 패키지는 NumPy와 Matplotlib 두 개입니다. 이 명령이 두 노트북의 셀도 차례대로 계산해 출력과 그림을 저장합니다. 설치 전에는 동봉한 [실행 결과](outputs/summary.md)와 실행된 노트북을 그대로 열어 보셔도 됩니다.

## 한 장씩 다시 실행하려면 🧭

| 장 | 명령 | 가장 먼저 설명해 볼 것 |
|---|---|---|
| 1. 선형대수 | `python run_all.py --step 1` | 전단 계수 1일 때 왜 원 맨 위의 25번 점이 (0, 1)에서 (1, 1)로 가는가? |
| 2. 미적분 | `python run_all.py --step 2` | 2와 4에서 잰 높이로 기울기 6을 어떻게 얻는가? 그림의 (1, 2)에서 기울기 화살표는 어느 쪽인가? |
| 3. 역전파 | `python run_all.py --step 3` | 입력이 (1, 0)인 샘플에서 두 번째 입력과 연결된 두 가중치의 기울기가 왜 정확히 0인가? |
| 4. 최적화 | `python run_all.py --step 4` | (5, 5)에서 (4, 4)로 한 칸씩 움직이면 왜 손실이 50에서 32로 줄어드는가? |
| 5. 확률·통계 | `python run_all.py --step 5` | 성공 확률이 30%와 70%일 때 각각 10번 중 성공을 평균 몇 번 기대하는가? |

개별 실행은 해당 결과를 갱신하고 이전 통합 요약을 지웁니다. 다섯 장을 공부한 뒤 `python run_all.py`를 다시 실행하면 최신 [결과 요약](outputs/summary.md)과 [통합 JSON](outputs/results.json)이 생깁니다. `--step`에는 기존 영문 이름 `linear`, `calculus`, `backprop`, `optimizer`, `probability`도 사용할 수 있습니다.

## 필수 내용과 제출물 🔎

| 어디서 볼까요? | 무엇을 확인할까요? |
|---|---|
| [선형대수](src/linear_algebra.py) | 세 행렬과 면적비, Power Iteration 고유값 약 4.6180, SVD 복원 |
| [미적분](src/calculus.py) | 중심차분으로 구한 미분값 약 6, 등고선과 기울기의 수직 관계 |
| [역전파 노트북](notebooks/backprop_derivation.ipynb) | 예측 확률 약 0.6473, 손실 약 0.4350, 각 층의 손계산과 NumPy 대조 |
| [최적화](src/optimizer.py) | 원형·타원형 함수에서 학습률과 Momentum의 효과 비교 |
| [확률 노트북](notebooks/probability_loss.ipynb) | 정규·베르누이 분포, Softmax 확률 합, 최대우도와 MSE·교차엔트로피 유도 |
| [요구사항 대응표](docs/requirements_checklist.md) | 필수 항목별 수식, 기준값, 실행 증거 및 구두 설명 위치 |

`outputs/`에 그림 8개와 수치 결과가 저장됩니다. 고정 입력 사진은 [data/](data/README.md)에 포함되어 있고, 패키지 버전은 [requirements.txt](requirements.txt)에 명시했습니다. **제출할 때는 전체 실행 후 소스, 사진, 두 노트북, outputs를 GitHub 저장소에 함께 올리고 저장소 URL을 제출하세요.** 가상환경 `.venv/`는 제외됩니다.

VS Code에서 노트북 셀을 직접 수정하고 실행할 때는 활성화된 가상환경에서 `python -m pip install ipykernel==6.29.5`를 한 번 실행하고, VS Code Python·Jupyter 확장에서 커널을 프로젝트의 `.venv`로 선택하세요.
