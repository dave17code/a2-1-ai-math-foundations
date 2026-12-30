"""(5, 5)에서 시작해 손실 x² + y²가 작은 쪽으로 이동합니다.

optimize()는 현재 위치의 기울기를 구하고 step()으로 한 걸음 이동합니다.
VanillaGD는 현재 기울기를 쓰고 Momentum은 직전까지 쌓인 기울기도 반영합니다.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .common import configure_plotting, save_figure


class VanillaGD:
    """theta <- theta - lr * gradient 규칙으로 파라미터를 갱신합니다."""

    def __init__(self, lr=0.1):
        """유한한 양수 학습률을 저장합니다."""
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr은 유한한 양수여야 합니다.")
        self.lr = float(lr)

    def step(self, parameters, gradient):
        """현재 위치에서 학습률(lr) × 기울기를 뺀 새 위치를 반환합니다."""
        parameters = np.asarray(parameters, dtype=float)
        gradient = np.asarray(gradient, dtype=float)
        if parameters.shape != gradient.shape:
            raise ValueError("parameters와 gradient의 shape이 같아야 합니다.")
        # (5, 5)에서 기울기는 (10, 10). lr=0.1이면 (1, 1)을 빼서 (4, 4)입니다.
        change = self.lr * gradient
        return parameters - change

    def reset(self):
        """공통 실행 인터페이스를 제공합니다. GD에는 누적 상태가 없습니다."""


class Momentum:
    """직전까지 누적한 값의 beta배에 현재 기울기를 더해 다음 위치를 구합니다."""

    def __init__(self, lr=0.1, beta=0.9):
        """학습률과 관성 계수를 검증하고 속도를 초기화합니다."""
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr은 유한한 양수여야 합니다.")
        if not np.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("beta는 0 이상 1 미만이어야 합니다.")
        self.lr = float(lr)
        self.beta = float(beta)
        self.velocity = None

    def step(self, parameters, gradient):
        """v <- beta*v + gradient, theta <- theta - lr*v를 계산합니다."""
        parameters = np.asarray(parameters, dtype=float)
        gradient = np.asarray(gradient, dtype=float)
        if parameters.shape != gradient.shape:
            raise ValueError("parameters와 gradient의 shape이 같아야 합니다.")
        if self.velocity is None:
            self.velocity = np.zeros_like(parameters)
        if self.velocity.shape != parameters.shape:
            raise ValueError("파라미터 shape 변경 전 reset()을 호출하세요.")
        # 첫 걸음은 누적값이 0이므로 GD와 같습니다. 둘째 걸음에서 차이가 납니다.
        # (4, 4)에서 각 축의 누적값은 0.9 × 10 + 8 = 17, 새 좌표는 4 - 0.1 × 17 = 2.3입니다.
        previous_part = self.beta * self.velocity
        self.velocity = previous_part + gradient
        change = self.lr * self.velocity
        return parameters - change

    def reset(self):
        """독립적인 새 실험을 위해 누적 속도를 제거합니다."""
        self.velocity = None


def quadratic(points, y_weight=1.0):
    """점 하나 또는 여러 점에서 손실 x² + y_weight × y²를 구합니다."""
    points = np.asarray(points, dtype=float)
    x = points[..., 0]
    y = points[..., 1]
    return x ** 2 + y_weight * y ** 2


def quadratic_gradient(point, y_weight=1.0):
    """x 방향 기울기 2x와 y 방향 기울기 2 × y_weight × y를 차례로 반환합니다."""
    point = np.asarray(point, dtype=float)
    return np.array([2.0 * point[0], 2.0 * y_weight * point[1]])


def optimize(optimizer, initial=(5.0, 5.0), steps=100, y_weight=1.0):
    """기울기 계산 → 이동 → 새 좌표 기록을 반복해 처음부터 끝까지의 경로를 반환합니다."""
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps는 0 이상의 정수여야 합니다.")
    point = np.array(initial, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("initial은 유한한 좌표 두 개여야 합니다.")
    if not np.isfinite(y_weight) or y_weight <= 0:
        raise ValueError("y_weight는 유한한 양수여야 합니다.")
    optimizer.reset()
    path = [point.copy()]
    for _ in range(steps):
        gradient = quadratic_gradient(point, y_weight)
        point = optimizer.step(point, gradient)
        path.append(point.copy())
    return np.asarray(path)


def summarize_path(path, y_weight=1.0, radius=0.1):
    """최종 오차와 진입 시점을 요약하며 일시적인 원점 통과를 구분합니다.

    sustained_step은 해당 시점부터 관측 종료까지 반경 안에 머문 첫 시점입니다.
    관측 종료 이후의 수렴을 보증하는 수학적 판정은 아닙니다.
    """
    norms = np.linalg.norm(path, axis=1)
    inside = norms < radius
    entries = np.flatnonzero(inside)
    stays_inside = np.logical_and.accumulate(inside[::-1])[::-1]
    sustained = np.flatnonzero(stays_inside)
    return {
        "final_point": path[-1].tolist(),
        "final_radius": float(norms[-1]),
        "final_loss": float(quadratic(path[-1], y_weight)),
        "first_entry_step": int(entries[0]) if entries.size else None,
        "sustained_step": int(sustained[0]) if sustained.size else None,
        "within_radius": bool(inside[-1]),
    }


def draw_contours(ax, limit, y_weight=1.0):
    """주어진 범위에 이차함수의 등고선과 최솟값 위치를 표시합니다."""
    values = np.linspace(-limit, limit, 241)
    xx, yy = np.meshgrid(values, values)
    zz = xx ** 2 + y_weight * yy ** 2
    levels = np.geomspace(max(limit ** 2 * 0.004, 0.02),
                          (1 + y_weight) * limit ** 2, 12)
    ax.contour(xx, yy, zz, levels=levels, colors="#b7c4d2",
               linewidths=0.7, alpha=0.85)
    ax.scatter([0], [0], c="#0f172a", s=55, marker="*", zorder=5,
               label="Minimum")
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x", ylabel="y")
    ax.set_aspect("equal", adjustable="box")


def plot_learning_rates(output_path):
    """정수로 확인하는 첫 걸음과 다섯 학습률의 수렴·진동·발산 경로를 그립니다."""
    rates = (0.1, 0.5, 1.0, 2.0, 1.1)
    labels = ("Converges", "Reaches zero in one step",
              "Oscillates without decay", "Diverges", "Diverges")
    colors = ("#2563eb", "#059669", "#d97706", "#b91c1c", "#dc2626")
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    results = {}
    for ax, lr, label, color in zip(axes.flat[1:], rates, labels, colors):
        # f=x²+y²에서는 theta_(t+1)=(1-2lr)*theta_t입니다.
        # |1-2lr|<1, 즉 0<lr<1이어야 원점으로 수렴합니다.
        path = optimize(VanillaGD(lr), steps=20)
        # lr=2의 경로는 매번 3배씩 커져 처음 세 점을 따로 확대해 보여줍니다.
        shown = path[:3] if lr == 2 else path
        limit = max(6.0, float(np.max(np.abs(shown))) * 1.15)
        draw_contours(ax, limit)
        ax.plot(shown[:, 0], shown[:, 1], "o--", color=color,
                markersize=3.5, linewidth=1.4, label="GD path")
        ax.scatter(*path[0], c=color, marker="s", s=70, zorder=6,
                   label="Start (5, 5)")
        ax.scatter(*shown[-1], c=color, marker="X", s=85, zorder=6,
                   label=f"Step {len(shown) - 1}")
        ax.set_title(f"lr = {lr:g} | {label}\n"
                     f"Each coordinate × {1 - 2 * lr:g}")
        ax.legend(loc="upper left", fontsize=8)
        results[str(lr)] = summarize_path(path)
        results[str(lr)]["multiplier"] = float(1 - 2 * lr)
        results[str(lr)]["first_step_point"] = path[1].tolist()
        if lr == 0.1:
            # 등고선의 두 점을 별도로 확대해 실제 이동 방향과 손실을 읽습니다.
            zoom = axes.flat[0]
            first, next_point = path[:2]
            zoom.set(xlim=(3.4, 5.7), ylim=(3.4, 5.7), xticks=(4, 5),
                     yticks=(4, 5), xlabel="x", ylabel="y",
                     title="One GD step | lr = 1/10")
            zoom.set_aspect("equal")
            zoom.grid(alpha=0.35)
            zoom.annotate("", xy=next_point, xytext=first,
                          arrowprops={"arrowstyle": "-|>", "lw": 2.5,
                                      "mutation_scale": 18, "color": color,
                                      "shrinkA": 4, "shrinkB": 4})
            for point, marker, y_offset in ((first, "s", 4), (next_point, "o", -18)):
                x, y = point
                zoom.scatter(x, y, marker=marker, s=50, color=color, zorder=4)
                zoom.annotate(f"({x:g}, {y:g})\nloss {quadratic(point):g}",
                              xy=point, xytext=(8, y_offset), textcoords="offset points")
        if lr == 2:
            results[str(lr)]["first_three_points"] = shown.tolist()
            results[str(lr)]["triples_each_step"] = bool(
                np.any(path[0] != 0) and np.array_equal(path[1:], -3 * path[:-1]))
            coordinates = " → ".join(f"{point[0]:g}" for point in shown)
            ax.set_title(f"lr = 2 | Diverges\nEach axis: {coordinates}")
        if lr == 0.5:
            # 마지막 점만 확인하면 '한 번에 도달'했는지 알 수 없습니다.
            results[str(lr)]["reaches_origin_in_one_step"] = bool(
                np.any(path[0] != 0) and np.all(path[1:] == 0)
            )
        if lr == 1.0:
            # 모든 연속 좌표의 부호 반전과 길이 보존을 직접 확인합니다.
            results[str(lr)]["alternates_without_decay"] = bool(
                np.any(path[0] != 0)
                and np.array_equal(path[1:], -path[:-1])
                and np.allclose(np.linalg.norm(path, axis=1),
                                np.linalg.norm(path[0]), rtol=1e-12, atol=0.0)
            )
    fig.suptitle("Gradient descent on f(x, y) = x² + y²", fontsize=17)
    save_figure(fig, output_path)
    assert results["0.5"]["reaches_origin_in_one_step"]
    assert results["1.0"]["alternates_without_decay"]
    assert results["1.1"]["final_radius"] > 10 * np.sqrt(50)
    return results


def _format_loss(value):
    """손실 크기에 맞춰 읽기 쉬운 형식으로 포맷합니다."""
    if value == 0:
        return "0"
    if value < 1e-3 or value >= 1e4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def plot_comparison(gd_path, momentum_path, lr, y_weight, output_path, beta=None):
    """동일 초기점·반복 횟수의 두 경로와 손실을 3패널(GD | Momentum | Loss)로 비교합니다.

    경로는 초기점을 포함한 shape=(steps+1,2) 배열이어야 합니다.
    lr, y_weight, beta에는 경로 생성에 사용한 값을 전달합니다.
    beta를 생략하면 경로에서 추론할 수 없는 관성 계수는 제목에 표시하지 않습니다.
    """
    gd_path = np.asarray(gd_path, dtype=float)
    momentum_path = np.asarray(momentum_path, dtype=float)
    if (gd_path.ndim != 2 or gd_path.shape[1:] != (2,) or len(gd_path) == 0
            or momentum_path.shape != gd_path.shape
            or not np.all(np.isfinite(gd_path))
            or not np.all(np.isfinite(momentum_path))):
        raise ValueError("두 경로는 동일한 shape=(steps+1,2)의 유한한 배열이어야 합니다.")
    if not np.array_equal(gd_path[0], momentum_path[0]):
        raise ValueError("공정한 비교를 위해 두 경로의 초기점이 같아야 합니다.")
    if beta is not None and (not np.isfinite(beta) or not 0 <= beta < 1):
        raise ValueError("beta는 0 이상 1 미만이어야 합니다.")

    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 6.0),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]},
        constrained_layout=False,
    )
    limit = max(6.0, float(np.max(np.abs([gd_path, momentum_path]))) * 1.1)
    steps_count = len(gd_path) - 1
    configs = (
        (axes[0], "Vanilla GD", gd_path, "#2563eb"),
        (axes[1], "Momentum", momentum_path, "#ea580c"),
    )

    for ax, label, path, color in configs:
        draw_contours(ax, limit, y_weight)
        loss = quadratic(path, y_weight)
        ax.plot(path[:, 0], path[:, 1], "o--", color=color,
                markersize=2.6, linewidth=1.15, alpha=0.78, label=f"{label} path",
                zorder=4)
        ax.scatter(*path[0], c="#0f172a", marker="s", s=62, zorder=6,
                   label=f"Start ({path[0, 0]:g}, {path[0, 1]:g})")
        ax.scatter(*path[-1], c=color, edgecolors="white", linewidths=1.0,
                   marker="X", s=105, zorder=7,
                   label=f"End (step {steps_count})")
        ax.set_title(f"{label}\nfinal loss = {_format_loss(float(loss[-1]))}",
                     fontsize=12)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5, frameon=False)

        axes[2].semilogy(np.arange(len(path)), np.maximum(loss, 1e-30),
                         color=color, linewidth=2.0,
                         label=f"{label} ({_format_loss(float(loss[-1]))})")
        axes[2].scatter(steps_count, max(float(loss[-1]), 1e-30),
                        color=color, edgecolors="white", linewidths=0.8,
                        s=55, zorder=5)

    axes[1].set_ylabel("")
    axes[2].set(xlabel="Update step", ylabel="Loss (log scale)",
                title="Loss at each recorded step")
    axes[2].grid(True, which="major", alpha=0.25)
    axes[2].legend(fontsize=9, framealpha=0.92)

    expression = "x² + y²" if y_weight == 1 else f"x² + {y_weight:g}y²"
    beta_label = f" | beta = {beta:g}" if beta is not None else ""
    fig.suptitle(f"f(x, y) = {expression} | lr = {lr:g}{beta_label}"
                 f" | {steps_count} updates",
                 fontsize=15, y=0.98)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.18, wspace=0.22)
    save_figure(fig, output_path)


def run_demo(output_dir):
    """학습률과 두 옵티마이저 실험을 실행하고 검증 가능한 결과를 반환합니다."""
    configure_plotting()
    np.random.seed(42)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rates = plot_learning_rates(output_dir / "04_gd_learning_rates.png")

    circle_gd = optimize(VanillaGD(0.1))
    circle_momentum = optimize(Momentum(0.1, 0.9))
    circle = {
        "lr": 0.1,
        "beta": 0.9,
        "steps": 100,
        "initial_point": circle_gd[0].tolist(),
        "first_step": {
            "start": circle_gd[0].tolist(),
            "gradient": quadratic_gradient(circle_gd[0]).tolist(),
            "move": (circle_gd[1] - circle_gd[0]).tolist(),
            "end": circle_gd[1].tolist(),
            "loss_before": float(quadratic(circle_gd[0])),
            "loss_after": float(quadratic(circle_gd[1])),
        },
        "gd": summarize_path(circle_gd),
        "momentum": summarize_path(circle_momentum),
    }
    assert circle["gd"]["final_radius"] < 0.1
    # GD의 닫힌 형태 theta_t = (1-2lr)^t * theta_0와 독립적으로 비교합니다.
    closed_form = np.array([5.0, 5.0]) * 0.8 ** 100
    assert np.allclose(circle_gd[-1], closed_form, rtol=1e-12, atol=1e-20)
    plot_comparison(circle_gd, circle_momentum, 0.1, 1.0,
                    output_dir / "05_optimizer_circle.png", beta=0.9)

    # 타원형 함수의 GD 안정 조건은 0<lr<0.1입니다.
    # 동일 lr=0.099에서는 GD의 y축 계수 -0.98 때문에 지그재그가 오래 남습니다.
    # Momentum이 항상 유리한 것은 아니며, 이 실험의 최종 손실로 이점을 확인합니다.
    ellipse_gd = optimize(VanillaGD(0.099), y_weight=10.0)
    ellipse_momentum = optimize(Momentum(0.099, 0.9), y_weight=10.0)
    ellipse = {
        "lr": 0.099,
        "beta": 0.9,
        "steps": 100,
        "initial_point": [5.0, 5.0],
        "gd": summarize_path(ellipse_gd, 10.0),
        "momentum": summarize_path(ellipse_momentum, 10.0),
    }
    assert ellipse["momentum"]["final_loss"] < ellipse["gd"]["final_loss"]
    assert ellipse["momentum"]["within_radius"]
    ellipse["final_loss_reduction_factor"] = (
        ellipse["gd"]["final_loss"] / ellipse["momentum"]["final_loss"]
    )
    plot_comparison(ellipse_gd, ellipse_momentum, 0.099, 10.0,
                    output_dir / "06_optimizer_ellipse.png", beta=0.9)

    # beta=0이면 같은 학습률의 GD와 일치해야 합니다.
    beta_zero = optimize(Momentum(0.1, 0.0))
    beta_zero_matches_gd = bool(np.array_equal(circle_gd, beta_zero))
    assert beta_zero_matches_gd
    return {
        "checks": {
            "gd_circle_radius_under_0_1": bool(circle["gd"]["final_radius"] < 0.1),
            "gd_matches_closed_form": bool(np.allclose(
                circle_gd[-1], closed_form, rtol=1e-12, atol=1e-20)),
            "lr_0_5_reaches_origin": rates["0.5"]["reaches_origin_in_one_step"],
            "lr_1_0_oscillates": rates["1.0"]["alternates_without_decay"],
            "lr_1_1_diverges": bool(rates["1.1"]["final_radius"] > 10 * np.sqrt(50)),
            "lr_2_triples_distance_each_step": rates["2.0"]["triples_each_step"],
            "momentum_ellipse_lower_final_loss": bool(
                ellipse["momentum"]["final_loss"] < ellipse["gd"]["final_loss"]),
            "momentum_ellipse_radius_under_0_1": bool(ellipse["momentum"]["within_radius"]),
            "beta_zero_matches_gd": beta_zero_matches_gd,
        },
        "learning_rates": rates,
        "circle": circle,
        "ellipse": ellipse,
        "beta_zero_matches_gd": beta_zero_matches_gd,
        "gd_circle_stability": "0 < lr < 1; lr=1 oscillates; lr>1 diverges",
        "gd_ellipse_stability": "0 < lr < 0.1",
        "interpretation": (
            "원형 함수에서는 GD가 안정적으로 더 빨리 수렴합니다. "
            "타원형 함수의 동일 lr=0.099, 100회 조건에서는 Momentum의 최종 오차가 작습니다. "
            "Momentum은 항상 더 빠르거나 경로가 항상 매끄러운 방법은 아닙니다."
        ),
    }