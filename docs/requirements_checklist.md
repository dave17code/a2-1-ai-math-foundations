# 필수 요구사항 대응표 ✅

전체 실행은 프로젝트 최상위에서 `python run_all.py`로 수행합니다. 실행 순서는 **선형대수 → 미적분 → 역전파 → 최적화 → 확률·통계**입니다.

수치 결과는 [통합 요약](../outputs/summary.md)과 [통합 JSON](../outputs/results.json)에서 확인합니다. 각 장은 아래 정수 계산부터 시작해 같은 모듈이나 노트북에서 수식 유도, 그림, 수치 기준까지 확인합니다. 중심차분의 작은 간격, 지정 가중치, 학습률, 분포 모수 등은 실제 계산값을 보존합니다.

## 1. 선형대수: 행렬 변환과 분해

구현: [`src/linear_algebra.py`](../src/linear_algebra.py) · 수치 증거: [`linear_results.json`](../outputs/linear_results.json)

| 필수 요구사항 | 구현 위치 | 확인할 결과와 기준 |
|---|---|---|
| 단위 원에 회전 행렬 적용, 전후 겹쳐 출력 | `rotation_matrix()`, `visualize_transformations()` | [01_matrix_transforms.png](../outputs/01_matrix_transforms.png)의 윗줄에서 90° 회전한 25번의 (0,1)→(−1,0), 아랫줄에서 45° 회전과 기준점 이동을 확인 |
| 스케일링 S(2, 0.5) 적용 | `scaling_matrix()`, `visualize_transformations()` | 0번의 (1,0)→(2,0)과 25번의 (0,1)→(0,0.5)을 함께 확인 |
| 전단 Sh(k) 적용 | `shear_matrix()`, `visualize_transformations()` | 같은 그림에서 k=1로 25번 점을 (1,1)로 옮기고, k=0.8에서 (0.8,1)과 비교 |
| 행렬식과 면적 변화율 비교, 오차 1% 이내 | `polygon_area()`, `visualize_transformations()` | JSON의 `transformations`; 단위 원 위 100개 점에 신발끈 공식을 적용해 구한 면적비와 `abs(det(A))`의 상대 오차 ≤0.01 |
| Power Iteration 직접 구현 | `power_iteration()` | 스케일링의 손계산 S(1,0)=(2,0), 고유값 2를 반복법과 대조. 기존 행렬의 고유값, 단위 고유벡터, 반복 수, 잔차는 JSON의 `power_iteration`에 기록 |
| `np.linalg.eig`와 비교, 고유값 오차 5% 이내 | `run_demo()`의 검증 코드 | A=`[[4,1],[1,3]]`에서 상대 오차 ≤0.05; `eig`는 검증에만 사용 |
| SVD 이미지 압축·복원 함수 | `compress_image_svd()`, `restore_image_svd()` | 작은 대각 그림의 밝기 8·4를 성분 1개, 2개로 복원한 뒤 `I≈U_k diag(s_k) V_kᵀ`를 사진에 적용. 입력은 [svd_sample.png](../data/svd_sample.png), 사진 출처와 축소 방법은 [데이터 설명](../data/README.md) |
| k=10, 50, 100 복원을 한 Figure에 비교 | `visualize_svd_compression()` | [02_svd_compression.png](../outputs/02_svd_compression.png): 위쪽 행에서 256×256 원본과 세 복원, MSE, 저장할 스칼라 수 비교 |
| 참고 가이드의 64×64 이하 흑백 이미지 | [64×64 입력](../data/svd_sample_64.png), `visualize_svd_compression()` | 같은 그림 아래쪽 행에서 `k=10·50·64`를 비교하고, 전체 성분을 쓴 복원이 수치 오차 범위에서 원본과 일치하는지 확인 |

면적비는 음수가 될 수 없으므로 `det(A)`의 절댓값과 비교합니다. Power Iteration은 일반적으로 **절댓값이 가장 큰 고유값**을 찾으며, 이 실험의 대칭 양의 정부호 행렬에서는 최대 고유값과 같습니다. SVD의 저장량은 숫자 개수이며 PNG 파일 바이트 수가 아닙니다.

## 2. 미적분: 수치 미분과 Gradient

구현: [`src/calculus.py`](../src/calculus.py) · 수치 증거: [`calculus_results.json`](../outputs/calculus_results.json)

| 필수 요구사항 | 구현 위치 | 확인할 결과와 기준 |
|---|---|---|
| 중심차분법 수치 미분 함수 | `numerical_derivative()` | `[f(x+h)-f(x-h)]/(2h)`. h=1에서 (16−4)/2=6을 실행한 뒤 h=1e-5 결과를 검증 |
| f(x)=x², x=3에서 해석적 미분 6과 비교 | `run_demo()` | JSON의 `derivative_absolute_error` ≤1e-4 |
| f(x,y)=x²+y²의 등고선 | `quadratic()`, `plot_gradient_field()` | [03_gradient_field.png](../outputs/03_gradient_field.png)의 동심원 |
| 여러 점의 Gradient 화살표 | `quadratic_gradient()`, `plot_gradient_field()` | ∇f=(2x,2y). 점 (1,2)의 화살표 (2,4)는 좌표 (3,6)에서 끝남 |
| Gradient와 등고선의 수직성 확인 | `plot_gradient_field()` | 점 (1,2)에서 접선 방향 (−2,1)과 기울기 (2,4)의 내적은 0. JSON의 `gradient_tangent_max_abs_cosine`으로 수직성도 확인 |

## 3. 역전파: 수식 → 손계산 → 코드 대조

구현·수식: [`notebooks/backprop_derivation.ipynb`](../notebooks/backprop_derivation.ipynb) · 수치 증거: [`backprop_results.json`](../outputs/backprop_results.json)

| 필수 요구사항 | 노트북 위치 | 확인할 결과와 기준 |
|---|---|---|
| 입력 2 → 은닉 2 → 출력 1 구조 | 1절 「계산에 등장하는 값과 shape」 | x, W1, b1, W2, b2 및 각 중간값의 shape 표 |
| 지정 입력·가중치·편향 사용 | 1절 및 초기화 코드 | x=`[1,0]`, W1=`[[0.1,0.2],[0.3,0.4]]`, b1=`[0,0]`, W2=`[0.5,0.6]`, b2=0 |
| Sigmoid 활성화와 BCE 손실 | 1~3절, `sigmoid()`, `forward()` | 은닉·출력에 Sigmoid 적용, `−[y log(ŷ)+(1−y)log(1−ŷ)]` 계산 |
| 순전파 수식 및 숫자 손계산 | 2절 「순전파 손계산」 | z1, a1, z2, y_pred의 계산식·대입 과정·중간값 기록 |
| ∂L/∂y_pred 유도 | 3-1절 | BCE 미분, shape `()` |
| ∂L/∂z2 유도 | 3-2절 | Sigmoid와 BCE 연쇄 법칙, `δ2=ŷ−y`, shape `()`; 체크포인트 1 |
| ∂L/∂W2 유도 | 3절 | `δ2 a1`, shape `(2,)` |
| ∂L/∂a1 유도 | 3절 | `δ2 W2`, shape `(2,)` |
| ∂L/∂z1 유도 | 4-1절 | `(δ2 W2) ⊙ a1 ⊙ (1−a1)`, shape `(2,)`; 체크포인트 2 |
| ∂L/∂W1 유도 | 4절 | `outer(δ1,x)`, shape `(2,2)`. 둘째 입력이 0이므로 둘째 열의 두 가중치 기울기는 정확히 0 |
| 각 계산 단계의 shape 표기 | 1~5절 | 수식 제목·표·NumPy 출력에 shape를 표기하고 코드에서 대조 |
| 손계산과 NumPy 결과 소수점 4자리 일치 | 5절 「손계산과 NumPy가 소수점 4자리까지 같은지 확인」 | 손계산 상수와 실제 계산값을 각각 반올림해 비교; JSON의 `manual_checks`, `manual_agreement_4dp` |
| 실행된 NumPy 검증 결과 | 5~7절, `backward()` | 노트북의 저장된 셀 출력과 JSON; 6절에서는 모든 매개변수 기울기를 중심차분으로 독립 검증 |

고정 예제의 빈 정답 항목에는 **`y_true=1`**을 적용합니다. 벡터는 수식에서 열벡터로 취급하고, NumPy에서는 `(2,)`로 저장합니다. 계산 중에는 정밀도를 유지하고 표시·대조할 때 소수점 4자리로 반올림합니다.

## 4. 최적화: 학습률과 Momentum

구현: [`src/optimizer.py`](../src/optimizer.py) · 수치 증거: [`optimizer_results.json`](../outputs/optimizer_results.json)

| 필수 요구사항 | 구현 위치 | 확인할 결과와 기준 |
|---|---|---|
| Vanilla GD 클래스 | `VanillaGD`, `optimize()` | `θₜ₊₁=θₜ−lr·∇f(θₜ)` 구현 |
| f(x,y)=x²+y²에 적용 | `quadratic()`, `quadratic_gradient()` | 초기점 (5,5)의 기울기는 (10,10). 학습률 1/10에서 (4,4)로 이동해 손실이 50에서 32로 감소 |
| lr=0.1, 100회 후 원점 반경 0.1 이내 | `run_demo()`의 원형 함수 실험 | JSON의 `circle.gd.final_radius` <0.1 |
| 등고선 위 점선 수렴 경로 | `plot_learning_rates()`, `plot_comparison()` | [04_gd_learning_rates.png](../outputs/04_gd_learning_rates.png), [05_optimizer_circle.png](../outputs/05_optimizer_circle.png)의 `o--` 경로 |
| lr≥0.5 범위의 발산 사례 | `plot_learning_rates()` | lr=2에서 각 좌표가 5→−15→45로 발산. lr=0.5, 1.0, 1.1 결과도 함께 비교 |
| Momentum, β=0.9 구현 | `Momentum` | 누적 속도와 매개변수 갱신 수식, 매 실험에서 속도 0으로 시작 |
| GD와 Momentum 경로를 한 Figure에 겹쳐 비교 | `plot_comparison()` | [05_optimizer_circle.png](../outputs/05_optimizer_circle.png): 동일 lr=0.1, 100회; 경로와 손실 곡선 |
| f(x,y)=x²+10y²에서 Momentum의 이점 확인 | `run_demo()`의 타원형 함수 실험 | [06_optimizer_ellipse.png](../outputs/06_optimizer_ellipse.png): 동일 lr=0.099, β=0.9, 100회; JSON의 `ellipse`에서 Momentum의 최종 손실·반경이 더 작음을 확인 |

`f=x²+y²`에서는 `θₜ₊₁=(1−2lr)θₜ`입니다. 따라서 **0<lr<1이면 수렴**, **lr=0.5이면 한 번에 원점 도달**, **lr=1이면 크기가 줄지 않는 진동**, **lr>1이면 발산**합니다. `lr≥0.5` 전체가 발산한다는 주장은 성립하지 않으므로, 해당 범위에 속하는 `lr=2`와 `lr=1.1`로 발산을 확인합니다.

Momentum의 이점은 타원형 함수의 명시된 조건에서 비교합니다. 원형 함수에서는 GD가 더 빨리 수렴하며, Momentum이 모든 학습률·함수에서 우월하다는 결론을 내리지 않습니다.

## 5. 확률·통계: 분포와 손실 함수

구현·수식: [`notebooks/probability_loss.ipynb`](../notebooks/probability_loss.ipynb) · 수치 증거: [`probability_results.json`](../outputs/probability_results.json)

| 필수 요구사항 | 노트북 위치 | 확인할 결과와 기준 |
|---|---|---|
| N(0,1), N(2,0.5) PDF를 한 Figure에 출력 | 1절, `normal_pdf()` | [07_normal_pdf.png](../outputs/07_normal_pdf.png)의 두 곡선 |
| B(0.3), B(0.7) PMF를 한 Figure에 출력 | 2절, `bernoulli_pmf()` | [08_bernoulli_pmf.png](../outputs/08_bernoulli_pmf.png)의 0·1 확률 막대와, 10회에서 1이 나올 기대 횟수 3회·7회 |
| Softmax 직접 구현 | 3절, `softmax()` | 같은 점수 [2,2]는 50%씩 배분. 서로 다른 점수와 큰 점수에서도 최댓값을 뺀 지수함수로 계산 |
| Softmax 출력 합과 1의 차이 1e-6 이내 | 3절 및 6절 | JSON의 `softmax.sum_error` ≤1e-6 |
| MSE 최소화와 정규분포 MLE 연결 | 4절 | 오차 [1,−1,2]에서 MSE=2. 독립 오차와 동일한 고정 분산을 가정해 우도에서 같은 최적점을 유도 |
| BCE 최소화와 베르누이 MLE 연결 | 5-1절 | 베르누이 우도의 음의 로그가 BCE 합이 됨을 유도 |
| Cross-Entropy 최소화와 카테고리 MLE 연결 | 5-2절 | one-hot 정답의 카테고리 우도 → 음의 로그 → Cross-Entropy |
| 수식 설명과 실행 결과 포함 | 4~6절 | Markdown 유도, NumPy 등식 검증, 저장된 셀 출력 및 `mle_identity_errors` |

정규분포 표기는 **N(평균, 분산)**으로 통일합니다. 따라서 N(2,0.5)의 표준편차는 √0.5입니다.

## 6. 파일·환경·코드 품질

| 필수 요구사항 | 프로젝트의 대응 |
|---|---|
| 선형대수 모듈 | [`src/linear_algebra.py`](../src/linear_algebra.py) |
| 미적분 모듈 | [`src/calculus.py`](../src/calculus.py) |
| 역전파 유도 노트북 | [`notebooks/backprop_derivation.ipynb`](../notebooks/backprop_derivation.ipynb) |
| 최적화 모듈 | [`src/optimizer.py`](../src/optimizer.py) |
| 확률·통계 노트북 | [`notebooks/probability_loss.ipynb`](../notebooks/probability_loss.ipynb) |
| 개요·실행 방법·주요 결과 README | [`README.md`](../README.md) |
| Python 3.8 이상 | Python 3.12 권장. Python 3.8~3.10용 고정 버전도 `requirements.txt`에서 자동 선택 |
| 사용 라이브러리·버전 명시 | [`requirements.txt`](../requirements.txt)에 정확한 버전 고정; 실제 실행 버전은 [`results.json`](../outputs/results.json)의 `python`, `versions` |
| NumPy로 수학 계산·구현 | 행렬·미분·역전파·최적화·확률 계산을 NumPy로 구현 |
| Matplotlib/Seaborn은 시각화에만 사용 | Matplotlib으로 그림 생성·이미지 입출력; Seaborn은 사용하지 않음 |
| `linalg.eig`는 검증 전용 | `linear_algebra.run_demo()`의 Power Iteration 대조에서만 호출 |
| 자동 미분 라이브러리 금지 | PyTorch·TensorFlow·JAX 미사용; 역전파 수식과 NumPy 연산을 직접 작성 |
| scikit-learn PCA·최적화 금지 | scikit-learn 미사용; SVD는 허용된 NumPy, 옵티마이저는 직접 구현 |
| 시드 42 고정 | [`run_all.py`](../run_all.py)의 단계별 `np.random.seed(42)` 및 각 노트북의 초기화 셀 |
| 시각화 PNG를 outputs에 저장 | `01_matrix_transforms.png`부터 `08_bernoulli_pmf.png`까지 위 표의 8개 파일 |
| 모든 클래스·함수 Docstring | `src/`, `run_all.py`, 노트북에서 정의한 함수·클래스·메서드에 설명 작성 |
| 수식을 주석 또는 Markdown에 명시 | 각 모듈의 수식 주석·Docstring 및 두 노트북의 단계별 Markdown |
| 재실행 가능한 실행 절차 | `python run_all.py`; 개별 단계는 `--step linear/calculus/backprop/optimizer/probability` 중 하나 선택 |
| 제출 형식 | 전체 프로젝트를 GitHub 저장소에 올리고 그 저장소 URL 제출 |

터미널 실행은 NumPy와 Matplotlib만 설치하면 됩니다. `run_all.py`가 파이썬 표준 라이브러리로 동봉된 두 노트북의 코드와 출력을 읽고 저장합니다. VS Code에서 별도로 셀을 실행할 때만 커널용 `ipykernel`을 설치합니다. 수학 계산에는 사용하지 않습니다. 부분 실행에서는 해당 단계의 JSON을 확인하고, 전체 결과 요약은 `python run_all.py`로 다시 생성합니다.

## 동료평가에서 코드와 원리를 설명할 때 🎙️

- **구조와 재현** · 선형대수 모듈은 행렬과 분해, 미적분 모듈은 기울기, 최적화 모듈은 그 기울기로 위치를 갱신하는 규칙을 맡습니다. 예시로 `shear_matrix()`의 첫 행과 `x′=x+y`를 대응시키고, 전단 계수만 0.8로 바꾸면 같은 점이 어디로 가는지 보여 주세요. 입력 사진, 고정 입력값, 시드 42, 패키지 버전을 같은 상태로 두고 전체 명령을 재실행합니다.
- **1·2장** · [학습 가이드](study_guide.md)에서 행렬식으로 예상한 면적비와 좌표로 직접 잰 면적비의 차이, 고유벡터의 기하학적 의미, 대칭행렬을 택한 이유와 잔차에 따른 종료 조건을 설명해 보세요.
- **3·4장** · 같은 손실이 첫 층의 각 가중치까지 전해지는 경로를 [역전파 노트북](../notebooks/backprop_derivation.ipynb)에서 따라가세요. [최적화 모듈](../src/optimizer.py)에서는 큰 학습률에서 발산하는 이유와 길쭉한 골짜기에서 Momentum의 누적 방향이 갖는 효과를 비교합니다.
- **5장** · [확률 노트북](../notebooks/probability_loss.ipynb)에 있는 정규 오차의 음의 로그우도 식에서 분산을 고정하면 왜 MSE와 같은 값을 최적점으로 고르는지 설명해 보세요. 참값을 하나 고르는 분류에서는 정답에 준 확률의 음의 로그가 손실이 됩니다.
