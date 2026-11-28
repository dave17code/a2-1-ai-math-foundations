"""중심차분법으로 미분을 계산하고 등고선과 Gradient의 관계를 확인합니다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .common import configure_plotting, save_figure


EXAMPLE_POINT = (1, 2)


def numerical_derivative(function, x, h=1e-5):
    """x 양옆의 두 점을 이은 직선의 기울기로 x에서의 미분값을 근사합니다."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h는 양의 유한한 수여야 합니다.")
    right_height = function(x + h)
    left_height = function(x - h)
    # 기울기 = 높이 차이 / 가로 거리. 가운데에서 양쪽으로 h씩 가므로 거리는 2h입니다.
    return float((right_height - left_height) / (2.0 * h))


def square(x):
    """수치 미분 예제 함수 f(x)=x²를 계산합니다."""
    return np.asarray(x) ** 2


def quadratic(x, y):
    """등고선에 사용할 이변수 함수 f(x,y)=x²+y²를 계산합니다."""
    return np.asarray(x) ** 2 + np.asarray(y) ** 2


def quadratic_gradient(points):
    """각 점 (x, y)에서 값이 가장 빨리 증가하는 방향 (2x, 2y)를 구합니다."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 2:
        raise ValueError("points의 마지막 축 크기는 2여야 합니다.")
    return 2.0 * points


def plot_gradient_field(output_path):
    """등고선 위 Gradient를 그리고, 단위 접선과의 최대 내적 오차를 반환합니다.

    원점에서는 Gradient가 0이라 방향을 정의할 수 없으므로 화살표를 생략합니다.
    원 위 접선 t=(-y,x)와 ∇f=(2x,2y)의 내적은 항상 0입니다.
    """
    configure_plotting()
    grid = np.linspace(-4, 7, 351)
    x_grid, y_grid = np.meshgrid(grid, grid)
    point = np.array(EXAMPLE_POINT)
    points = np.array([(-1, 0), (0, -1), (1, -1), (-1, 1), EXAMPLE_POINT])
    gradients = quadratic_gradient(points)
    tangents = np.column_stack((-points[:, 1], points[:, 0]))
    unit_gradients = gradients / np.linalg.norm(gradients, axis=1, keepdims=True)
    unit_tangents = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    # 등고선을 따라 걸으면 높이가 일정합니다. 접선과 기울기 사이 각도는 90°입니다.
    cosines = np.sum(unit_gradients * unit_tangents, axis=1)
    orthogonality_error = float(np.max(np.abs(cosines)))

    fig, ax = plt.subplots(figsize=(7.4, 7.5))
    contours = ax.contour(
        x_grid, y_grid, quadratic(x_grid, y_grid), levels=[1, 5, 16, 36],
        colors="#8995a5", linewidths=1.2,
    )
    ax.clabel(contours, fontsize=9, fmt="f = %g", manual=[(1, 0), (2.2, 0), (4, 0), (6, 0)])

    tangent = tangents[-1]
    endpoints = [point - tangent, point + tangent]
    ax.plot(*np.transpose(endpoints), color="#245e92", linewidth=2.2,
            linestyle="--", label="Tangent at (1, 2)")
    ax.quiver(
        points[:, 0], points[:, 1], gradients[:, 0], gradients[:, 1],
        color=["#516274"] * (len(points) - 1) + ["#ae3b16"],
        angles="xy", scale_units="xy", scale=1, width=0.006, zorder=4,
    )
    tip = point + gradients[-1]  # ∇f를 실제 크기로 그려 끝점에서 각 축의 이동량을 읽습니다.
    ax.scatter(*point, s=32, color="#ae3b16", zorder=5)
    ax.annotate("(1, 2)", point, xytext=(-7, -17), textcoords="offset points",
                ha="right", weight="bold", color="#842d11")
    ax.annotate("(3, 6)", tip, xytext=(8, 0), textcoords="offset points",
                va="center", weight="bold", color="#842d11")
    ax.scatter([0], [0], s=25, color="#23344c", zorder=5)
    ax.set(
        xlim=(-3.6, 6.7), ylim=(-3.6, 6.7), xlabel="x", ylabel="y",
        xticks=range(-3, 7), yticks=range(-3, 7),
        title=r"$f(x,y)=x^2+y^2$" + "\n" + "Gradient at (1, 2): 2 right, 4 up",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", framealpha=0.95, fontsize=10)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, Path(output_path))
    return orthogonality_error


def run_demo(output_dir):
    """미적분 필수 실험을 실행하고 검증 수치와 그림 경로를 반환합니다."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x = 3
    h = 1
    # 이차함수에서는 x 양옆에 같은 거리를 두면 h=1이어도 중심차분이 미분과 일치합니다.
    left, right = x - h, x + h
    integer_slope = numerical_derivative(square, x, h=h)
    point = np.array(EXAMPLE_POINT)
    gradient = quadratic_gradient(point)
    tangent = np.array([-point[1], point[0]])
    derivative = numerical_derivative(square, x, h=1e-5)
    expected = 2 * x  # x²의 미분은 2x이므로 x=3에서 기울기는 6입니다.
    absolute_error = float(np.abs(derivative - expected))
    assert absolute_error <= 1e-4, "중심차분 미분 오차가 허용 범위를 벗어났습니다."

    figure_path = output_dir / "03_gradient_field.png"
    orthogonality_error = plot_gradient_field(figure_path)
    assert orthogonality_error <= 1e-12, "Gradient와 등고선 접선의 수직성을 확인하세요."
    return {
        "integer_difference": {
            "x": x, "h": h, "left_x": left, "right_x": right,
            "left_height": int(square(left)), "right_height": int(square(right)),
            "derivative": integer_slope,
        },
        "integer_gradient": {
            "point": point.tolist(), "vector": gradient.tolist(),
            "tip": (point + gradient).tolist(), "tangent": tangent.tolist(),
            "dot_product": float(gradient @ tangent),
        },
        "numerical_derivative": derivative,
        "analytic_derivative": expected,
        "derivative_absolute_error": absolute_error,
        "derivative_tolerance": 1e-4,
        "gradient_tangent_max_abs_cosine": orthogonality_error,
        "checks": {
            "central_difference_within_1e_4": bool(absolute_error <= 1e-4),
            "gradient_perpendicular_to_contour": bool(orthogonality_error <= 1e-12),
        },
        "figures": [figure_path.name],
    }
