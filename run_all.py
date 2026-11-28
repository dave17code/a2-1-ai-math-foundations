"""미션 순서대로 실험과 노트북을 실행하고 검증 결과를 저장합니다.

전체: python run_all.py
개별: python run_all.py --step 1 (또는 --step linear)
"""

import argparse
import base64
from contextlib import redirect_stdout, redirect_stderr
import io
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import matplotlib

# 터미널에서는 GUI 창 없이 저장하고, 노트북 그림도 실제 PNG로 기록합니다.
matplotlib.use("Agg")
import numpy as np

from src import calculus, linear_algebra, optimizer

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
STEPS = ("linear", "calculus", "backprop", "optimizer", "probability")
STEP_NUMBERS = {str(number): name for number, name in enumerate(STEPS, start=1)}
TITLES = {
    "linear": "01. 선형대수: 변환 · 고유값 · SVD",
    "calculus": "02. 미적분: 중심차분 · Gradient",
    "backprop": "03. 역전파: 손계산 · NumPy 검증",
    "optimizer": "04. 최적화: GD · Momentum",
    "probability": "05. 확률: 분포 · Softmax · MLE",
}
NOTEBOOKS = {
    "backprop": "backprop_derivation.ipynb",
    "probability": "probability_loss.ipynb",
}


def save_json(path, value):
    """NumPy 스칼라가 제거된 결과를 UTF-8 JSON으로 저장합니다."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def execute_notebook(filename):
    """이 프로젝트의 순수 Python 셀을 순서대로 실행해 실제 출력과 그림을 저장합니다.

    두 노트북에는 매직 명령이나 마지막 표현식만으로 표시하는 셀이 없습니다.
    공통 namespace에서 exec로 계산하며, stdout과 plt.show()의 PNG를 기록합니다.
    별도 서버·통신 포트 없이 동작하고, 셀 오류나 assert 실패는 즉시 전달합니다.
    """
    import matplotlib.pyplot as plt

    path = ROOT / "notebooks" / filename
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if notebook["nbformat"] != 4:
        raise ValueError(f"{filename}: 이 프로젝트는 v4 노트북을 사용합니다.")
    namespace = {"__name__": "__main__"}
    previous_directory = Path.cwd()
    execution_count = 0
    try:
        os.chdir(ROOT)
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            outputs = []
            stdout, stderr = io.StringIO(), io.StringIO()

            def flush_streams():
                """출력 버퍼를 실제 발생 순서에 맞춰 노트북 stream으로 옮깁니다."""
                for stream, name in ((stdout, "stdout"), (stderr, "stderr")):
                    value = stream.getvalue()
                    if value:
                        outputs.append({"output_type": "stream", "name": name, "text": value})
                        stream.seek(0)
                        stream.truncate(0)

            def capture_figures(*args, **kwargs):
                """열린 Figure를 PNG로 기록해 노트북에 표시하고 창을 닫습니다."""
                flush_streams()
                for figure_number in plt.get_fignums():
                    figure = plt.figure(figure_number)
                    buffer = io.BytesIO()
                    figure.savefig(buffer, format="png", bbox_inches="tight")
                    png = base64.b64encode(buffer.getvalue()).decode("ascii")
                    outputs.append({"output_type": "display_data",
                                    "data": {"image/png": png}, "metadata": {}})
                    plt.close(figure)

            with redirect_stdout(stdout), redirect_stderr(stderr), patch.object(plt, "show", capture_figures):
                source = "".join(cell["source"])
                exec(compile(source, f"{filename}:cell-{execution_count}", "exec"), namespace)
                capture_figures()
                flush_streams()
            cell["outputs"] = outputs
            cell["execution_count"] = execution_count
        notebook["metadata"]["kernelspec"] = {
            "display_name": "Python 3", "language": "python", "name": "python3",
        }
        notebook["metadata"]["language_info"] = {
            "name": "python", "version": platform.python_version(),
            "file_extension": ".py", "mimetype": "text/x-python", "pygments_lexer": "ipython3",
        }
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    finally:
        plt.close("all")
        os.chdir(previous_directory)


def explain_result(step, result):
    """각 단계의 실제 계산 결과에서 처음 확인할 숫자를 골라 설명합니다."""
    if step == "linear":
        shear = result["transformations"]["shear"]
        x, y = shear["after"]
        return (f"전단 계수 {shear['matrix'][0][1]:g}일 때 맨 위 {shear['point_index']}번 점 "
                f"(0, 1)은 오른쪽 한 칸 떨어진 ({x:g}, {y:g})에 도착합니다.")
    if step == "calculus":
        sample = result["integer_difference"]
        gx, gy = result["integer_gradient"]["vector"]
        return (f"x²의 기울기 = ({sample['right_height']:g} − {sample['left_height']:g}) ÷ "
                f"({sample['right_x']:g} − {sample['left_x']:g}) = {sample['derivative']:g}. "
                f"등고선 그림의 (1, 2)에서 기울기 화살표는 오른쪽 {gx:g}칸, 위 {gy:g}칸을 가리킵니다.")
    if step == "backprop":
        sample = result["zero_input_example"]
        g1, g2 = sample["gradients"]
        return (f"이 샘플의 두 번째 입력은 {sample['second_input']:g}입니다. 여기에 연결된 "
                f"두 가중치의 기울기는 ({g1:g}, {g2:g})이고, 각각 1씩 올려도 손실 변화는 "
                f"{sample['loss_change']:g}입니다. 신경망의 예측 확률은 {result['forward']['y_pred']:.4f}입니다.")
    if step == "optimizer":
        sample = result["circle"]["first_step"]
        x, y = sample["start"]
        next_x, next_y = sample["end"]
        return (f"({x:g}, {y:g})에서 ({next_x:g}, {next_y:g})로 한 번 이동하면 "
                f"손실은 {sample['loss_before']:g}에서 {sample['loss_after']:g}로 줄어듭니다.")
    low, high = result["bernoulli_expected_ones_in_10"]
    return (f"성공 확률 30%와 70%에서 10회당 기대 성공 횟수는 각각 {low:g}회와 {high:g}회입니다. "
            f"숫자 예측 실험의 평균제곱오차는 {result['regression_example']['mse']:g}입니다.")


def run_step(step):
    """한 단계를 실행한 뒤 실제 검사 결과를 확인하고 JSON을 저장합니다."""
    np.random.seed(42)
    result_path = OUTPUT_DIR / f"{step}_results.json"
    if step in NOTEBOOKS:
        # 실패 시 과거 JSON을 새 결과로 읽지 않도록 해당 결과만 제거합니다.
        result_path.unlink(missing_ok=True)
        execute_notebook(NOTEBOOKS[step])
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        module = {"linear": linear_algebra, "calculus": calculus, "optimizer": optimizer}[step]
        result = module.run_demo(OUTPUT_DIR)
    checks = result.get("checks", {})
    if not checks or not all(value is True for value in checks.values()):
        raise AssertionError(f"{step}: 수치 검증을 통과하지 못했습니다: {checks}")
    save_json(result_path, result)
    print(f"  {explain_result(step, result)}", flush=True)
    print(f"  PASS: 수치 검증 {len(checks)}개", flush=True)
    return result


def write_summary(results):
    """이번 전체 실행의 결과를 사람이 읽는 표와 기계가 읽는 JSON으로 저장합니다."""
    linear = results["linear"]
    calculus_result = results["calculus"]
    backprop = results["backprop"]
    optimization = results["optimizer"]
    probability = results["probability"]
    max_area_error = max(item["relative_error"] for item in linear["transformations"].values())
    circle = optimization["circle"]
    ellipse = optimization["ellipse"]
    check_count = sum(len(item["checks"]) for item in results.values())
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib")}
    report = {
        "status": "PASS", "seed": 42, "numerical_checks_passed": check_count,
        "python": platform.python_version(), "versions": versions,
        "results": results,
    }
    save_json(OUTPUT_DIR / "results.json", report)
    lines = [
        "# 실행 결과 ✅", "",
        f"전체 실행 완료 · 수치 검증 **{check_count}/{check_count} PASS** · 난수 시드 **42**", "",
        "수치 검사는 아래 오차·등식 조건을 확인합니다. 수식 유도와 시각화의 필수 항목은 "
        "[요구사항 대응표](../docs/requirements_checklist.md)에서 확인할 수 있습니다.", "",
        "## 다섯 장에서 손으로 확인할 계산 🧮", "",
        "| 장 | 이번 실행에서 확인한 계산 |", "|---|---|",
        *(f"| {number}장 | {explain_result(step, results[step])} |"
          for number, step in enumerate(STEPS, start=1)), "",
        "## 1. 주요 검증 수치", "",
        "| 항목 | 이번 실행 결과 | 기준 |",
        "|---|---|---|",
        f"| 면적비 최대 상대 오차 | {max_area_error:.3e} ({max_area_error*100:.3e}%) | 1% 이하 |",
        f"| Power Iteration 고유값 | {linear['power_iteration']['eigenvalue']:.10f} | 기준값 {linear['power_iteration']['reference_eigenvalue']:.10f} |",
        f"| 고유값 상대 오차 | {linear['power_iteration']['relative_error']:.3e} | 5% 이하 |",
        f"| 중심차분 f′(3) | {calculus_result['numerical_derivative']:.10f} | 해석적 미분 6 |",
        f"| 미분 절대 오차 | {calculus_result['derivative_absolute_error']:.3e} | 1e-4 이하 |",
        f"| 역전파 손계산 대조 | {'일치' if backprop['manual_agreement_4dp'] else '불일치'} | 소수점 4자리 |",
        f"| 역전파 중심차분 최대 오차 | {backprop['gradcheck_max_abs_error']:.3e} | 1e-7 미만 |",
        f"| GD, 원형 함수, lr=0.1, 100회 반경 | {circle['gd']['final_radius']:.3e} | 0.1 미만 |",
        f"| Softmax 합의 오차 | {probability['softmax']['sum_error']:.3e} | 1e-6 이하 |", "",
        "## 2. SVD 이미지 복원", "",
        "같은 공개 흑백 사진을 사용했습니다. 256×256에서 필수 순위 10·50·100을 비교하고, "
        "64×64에서는 가능한 마지막 성분까지 포함했을 때의 결과를 확인합니다.", "",
        "| 입력 크기 | k | 복원 MSE | 저장할 숫자 | 원본 대비 숫자 수 |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in (linear["svd"], linear["svd_reference"]):
        height, width = dataset["image_shape"]
        for item in dataset["reconstructions"].values():
            lines.append(f"| {height}×{width} | {item['k']} | {item['mse']:.3e} | "
                         f"{item['stored_scalars']:,} | {item['scalar_ratio']:.2%} |")
    lines += [
        "", "비율은 압축 인자의 숫자 수 `k × (높이 + 너비 + 1)`을 원본 픽셀 수로 나눈 값입니다. "
        "64×64에서 k=64이면 수치 오차 범위에서 원본을 복원하고 저장할 숫자 수는 원본보다 많습니다. "
        "PNG 파일의 바이트 크기는 별개입니다.", "",
        "![SVD 복원 비교](02_svd_compression.png)", "",
        "## 3. 옵티마이저 비교", "",
        "초기점은 모두 `(5, 5)`, 갱신 횟수는 100회, Momentum의 β는 0.9입니다.", "",
        "| 함수 / 학습률 | 옵티마이저 | 최종 반경 | 최종 손실 | 반경 0.1 안에 유지되는 첫 회차* |",
        "|---|---|---|---|---|",
    ]
    for title, experiment in (("x²+y² / 0.1", circle), ("x²+10y² / 0.099", ellipse)):
        for name, label in (("gd", "Vanilla GD"), ("momentum", "Momentum")):
            item = experiment[name]
            sustained = item['sustained_step'] if item['sustained_step'] is not None else "100회 안에 없음"
            lines.append(f"| {title} | {label} | {item['final_radius']:.6g} | {item['final_loss']:.6g} | {sustained} |")
    lines += [
        "", "*해당 회차부터 100회차까지 관측한 점이 모두 반경 안에 있다는 뜻입니다.", "",
        "원형 함수에서는 GD가 더 빠르게 수렴합니다. 타원형 함수의 동일 lr=0.099 조건에서는 "
        "Momentum의 최종 오차가 더 작습니다. 알고리즘 간 보편적인 우열을 뜻하지 않습니다.", "",
        "![타원형 함수 경로 비교](06_optimizer_ellipse.png)", "",
        "## 4. 실험에서 사용하는 해석", "",
        "- 빈 정답 항목은 `y_true=1`로 적용합니다.",
        "- `N(2, 0.5)`의 두 번째 인자는 분산입니다. 표준편차는 √0.5입니다.",
        "- `x²+y²`의 GD는 `θₜ₊₁=(1−2lr)θₜ`이므로 `0<lr<1`에서 수렴합니다. "
        "`lr=0.5`는 한 번에 도달, `lr=1`은 진동, `lr=1.1`은 발산합니다.", "",
        "## 5. 실행 환경", "",
        f"Python {platform.python_version()} · " + " · ".join(f"{key} {value}" for key, value in versions.items()), "",
        "NumPy로 계산하고 Matplotlib으로 그림을 그렸습니다. 두 노트북도 같은 Python에서 실행했습니다.", "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """명령줄에서 선택한 단계를 실행하고 전체 실행일 때 통합 보고서를 만듭니다."""
    parser = argparse.ArgumentParser(description="A2-1 AI 수학 필수 실험")
    parser.add_argument("--step", choices=("all",) + tuple(STEP_NUMBERS) + STEPS, default="all",
                        help="1 선형대수, 2 미적분, 3 역전파, 4 최적화, 5 확률 (기본값: 전체)")
    args = parser.parse_args()
    step_name = STEP_NUMBERS.get(args.step, args.step)
    if sys.flags.optimize:
        raise RuntimeError("검증 assert가 필요하므로 python -O 옵션 없이 실행하세요.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 부분 실행 또는 중간 실패 후 과거 통합 PASS가 현재 실행으로 오인되지 않게 합니다.
    for filename in ("summary.md", "results.json"):
        (OUTPUT_DIR / filename).unlink(missing_ok=True)
    selected = STEPS if step_name == "all" else (step_name,)
    results = {}
    for step in selected:
        print(TITLES[step], flush=True)
        results[step] = run_step(step)
    if step_name == "all":
        write_summary(results)
        print("완료: outputs/summary.md 및 outputs/results.json", flush=True)
    else:
        print(f"완료: outputs/{step_name}_results.json", flush=True)
        print("통합 결과를 다시 만들려면 python run_all.py를 실행하세요.", flush=True)


if __name__ == "__main__":
    main()
