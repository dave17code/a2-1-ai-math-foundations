"""행렬 변환, Power Iteration, SVD 이미지 압축을 NumPy로 구현합니다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .common import configure_plotting, save_figure


def rotation_matrix(theta):
    """원점에서의 거리를 유지하면서 점을 theta라디안만큼 반시계 방향으로 돌립니다."""
    cosine = np.cos(theta)
    sine = np.sin(theta)
    return np.array([
        [cosine, -sine],  # 새 x = cos(theta) * x - sin(theta) * y
        [sine, cosine],   # 새 y = sin(theta) * x + cos(theta) * y
    ], dtype=float)


def scaling_matrix(sx, sy):
    """가로 좌표에 sx를, 세로 좌표에 sy를 곱합니다."""
    return np.array([[sx, 0.0], [0.0, sy]], dtype=float)


def shear_matrix(k):
    """높이 y를 유지하고 가로로 k*y만큼 밉니다. k=0.8이면 (0, 1)은 (0.8, 1)이 됩니다."""
    return np.array([[1.0, float(k)], [0.0, 1.0]])


def unit_circle(n_points=720):
    """중복 끝점을 제외한 단위 원 표본을 shape (2, n_points)로 반환합니다."""
    if n_points < 3:
        raise ValueError("원의 다각형 근사에는 최소 3개의 점이 필요합니다.")
    angles = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    points = np.vstack((np.cos(angles), np.sin(angles)))
    # 좌표축에 정확히 놓이는 점의 삼각함숫값은 0, 1, −1입니다.
    for quarter, point in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        if quarter * n_points % 4 == 0:
            points[:, quarter * n_points // 4] = point
    return points


def polygon_area(points):
    """shape (2, n)의 순서 있는 꼭짓점에 신발끈 공식을 적용해 면적을 구합니다."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] != 2 or points.shape[1] < 3:
        raise ValueError("points의 shape은 (2, n)이고 n >= 3이어야 합니다.")
    x, y = points
    # 각 점과 다음 점을 짝짓습니다. 마지막 점의 다음 점은 첫 점입니다.
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)
    twice_signed_area = np.dot(x, next_y) - np.dot(y, next_x)
    return float(abs(twice_signed_area) / 2)


def visualize_transformations(output_path):
    """원에 세 변환을 적용하고 |det(A)|와 독립적으로 계산한 면적비를 비교합니다."""
    configure_plotting()
    # 0과 2π는 같은 위치이므로 서로 다른 100개 점을 만든 뒤 선을 닫습니다.
    circle = unit_circle(n_points=100)
    original_area = polygon_area(circle)
    # 90°에서는 (x, y) → (−y, x)이므로 행렬 원소를 정수로 정확히 적을 수 있습니다.
    quarter_turn = np.array([[0, -1], [1, 0]])
    scale = scaling_matrix(2, 0.5)
    transforms = [
        ("rotation_90", "Rotation 90°", quarter_turn, 25),
        ("scaling", "Scaling (2, 1/2)", scale, 0),
        ("shear", "Shear k = 1", shear_matrix(1), 25),
        ("rotation", "Rotation 45°", rotation_matrix(np.pi / 4), 25),
        ("scaling_top", "Scaling (2, 1/2)", scale, 25),
        ("shear_0_8", "Shear k = 0.8", shear_matrix(0.8), 25),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.5), constrained_layout=True)
    results = {}
    original_closed = np.column_stack((circle, circle[:, 0]))
    for ax, (key, title, matrix, point_number) in zip(axes.flat, transforms):
        # 매번 원본 100개 점에 같은 행렬을 곱하고, 표시할 한 점을 같은 번호로 읽습니다.
        transformed = matrix @ circle
        determinant = float(np.linalg.det(matrix))
        area_ratio = polygon_area(transformed) / original_area
        relative_error = abs(area_ratio - abs(determinant)) / abs(determinant)
        after_closed = np.column_stack((transformed, transformed[:, 0]))
        ax.plot(*original_closed, color="#2563eb", linestyle="--", linewidth=1.8,
                label="Original", zorder=3)
        ax.plot(*after_closed, color="#cf5929", linewidth=2,
                label="Transformed", zorder=2)
        ax.fill(*after_closed, color="#e36b38", alpha=0.06)
        original_marker = circle[:, point_number]
        transformed_marker = transformed[:, point_number]
        ax.annotate("", xy=transformed_marker, xytext=original_marker,
                    arrowprops=dict(arrowstyle="-|>", color="#242830", lw=1.6,
                                    mutation_scale=14, shrinkA=3, shrinkB=3), zorder=4)
        ax.scatter(*original_marker, facecolor="white", edgecolor="#2563eb",
                   marker="o", s=65, linewidth=2, zorder=5)
        ax.scatter(*transformed_marker, color="#a34218", marker="x", s=64,
                   linewidth=2, zorder=5)
        limit = max(1.0, float(np.max(np.abs(transformed)))) * 1.24
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="#94a3b8", linewidth=0.7)
        ax.axvline(0, color="#94a3b8", linewidth=0.7)
        ax.grid(alpha=0.2)
        x, y = original_marker
        new_x, new_y = transformed_marker
        arrow = "≈" if key == "rotation" else "="
        ax.set_title(f"{title} · point {point_number}\n"
                     f"A({x:g}, {y:g}) {arrow} ({new_x:.3g}, {new_y:.3g})", fontsize=12)
        ax.set_xlabel(f"|det| = {abs(determinant):g}    area ratio ≈ {area_ratio:.5g}")
        if key == "rotation_90":
            ax.legend(loc="lower right", fontsize=8)
        assert relative_error <= 0.01, "행렬식과 면적비의 상대 오차가 1%를 넘었습니다."
        results[key] = {
            "matrix": matrix.tolist(), "point_index": point_number,
            "before": original_marker.tolist(), "after": transformed_marker.tolist(),
            "determinant": determinant, "area_ratio": float(area_ratio),
            "relative_error": float(relative_error),
            "within_one_percent": bool(relative_error <= 0.01),
        }
    fig.suptitle("One rule for all 100 points · follow the arrow from the circle to the cross",
                 fontsize=15)
    save_figure(fig, output_path)
    return results


def power_iteration(matrix, tol=1e-10, max_iter=10000, initial=None):
    """Power Iteration으로 절댓값이 가장 큰 고유값, 고유벡터, 반복 수를 구합니다.

    서로 다른 크기의 지배 고유값이 존재하고 초기 벡터가 그 고유벡터 성분을
    가져야 수렴합니다. 일반 행렬의 '가장 큰 양의 고유값'을 보장하지 않습니다.
    고유값은 Rayleigh quotient, 수렴은 잔차 ||Av - lambda*v||로 판정합니다.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError("matrix는 비어 있지 않은 정사각 행렬이어야 합니다.")
    if not np.all(np.isfinite(matrix)) or tol <= 0 or max_iter < 1:
        raise ValueError("유한한 행렬, 양의 tol 및 max_iter가 필요합니다.")
    n = matrix.shape[0]
    vector = np.ones(n) if initial is None else np.asarray(initial, dtype=float).copy()
    if vector.shape != (n,) or not np.all(np.isfinite(vector)):
        raise ValueError("initial은 길이가 행렬 크기와 같은 유한 벡터여야 합니다.")
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("초기 벡터는 영벡터일 수 없습니다.")
    vector /= length
    scale = max(1.0, float(np.linalg.norm(matrix)))
    for iteration in range(1, max_iter + 1):
        # 행렬을 곱한 뒤 길이를 1로 맞추면 크기 폭증 없이 방향 변화를 따라갈 수 있습니다.
        multiplied = matrix @ vector
        length = np.linalg.norm(multiplied)
        if length == 0:
            raise ValueError("초기/반복 벡터가 영공간에 있습니다. 다른 초기값을 사용하세요.")
        vector = multiplied / length
        # A가 이 방향을 얼마나 늘리는지 구한 뒤, A v와 λ v가 얼마나 가까운지 확인합니다.
        transformed_vector = matrix @ vector
        eigenvalue = float(vector @ transformed_vector)
        residual = np.linalg.norm(transformed_vector - eigenvalue * vector)
        if residual <= tol * scale:
            # v와 -v는 같은 고유직선을 나타내므로 가장 큰 절댓값의 성분을 양수로 통일합니다.
            if vector[np.argmax(np.abs(vector))] < 0:
                vector = -vector
            return eigenvalue, vector, iteration
    raise RuntimeError("Power Iteration이 max_iter 이내에 수렴하지 않았습니다.")


def compress_image_svd(image, k):
    """흑백 이미지 I≈U_k diag(s_k) Vt_k의 독립적인 세 압축 인자를 반환합니다.

    각 인자는 필요한 k개 성분만 복사하여 전체 SVD 배열을 참조하지 않습니다.
    저장할 숫자 수는 k*(높이+너비+1)이며, PNG 파일 바이트 수와는 다릅니다.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not np.all(np.isfinite(image)):
        raise ValueError("image는 유한한 2차원 흑백 배열이어야 합니다.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= min(image.shape):
        raise ValueError("k는 1부터 min(image.shape) 사이의 정수여야 합니다.")
    u, singular_values, vt = np.linalg.svd(image, full_matrices=False)
    # 앞에서부터 k개를 고르면 영향이 큰 패턴부터 보관합니다.
    row_patterns = u[:, :k].copy()
    strengths = singular_values[:k].copy()
    column_patterns = vt[:k, :].copy()
    return row_patterns, strengths, column_patterns


def restore_image_svd(u, singular_values, vt):
    """압축 인자에서 (U_k * s_k) @ Vt_k로 이미지를 복원합니다."""
    u = np.asarray(u, dtype=float)
    singular_values = np.asarray(singular_values, dtype=float)
    vt = np.asarray(vt, dtype=float)
    if (u.ndim != 2 or singular_values.ndim != 1 or vt.ndim != 2
            or u.shape[1] != singular_values.size or vt.shape[0] != singular_values.size):
        raise ValueError("U, s, Vt의 shape이 서로 맞지 않습니다.")
    # 픽셀 하나는 각 성분의 '행 값 × 세기 × 열 값'을 더해 복원합니다.
    weighted_rows = u * singular_values
    return weighted_rows @ vt


def _svd_experiment(image, ranks):
    """크기 하나의 이미지에서 SVD를 한 번 계산하고 복원·저장량 지표를 구합니다."""
    image = np.asarray(image, dtype=float)
    u, singular_values, vt = compress_image_svd(image, max(ranks))
    # 압축 함수가 반환한 세 배열이 전체 SVD의 임시 작업 배열에서 분리됐는지 확인합니다.
    compact_api = all(factor.flags.owndata for factor in (u, singular_values, vt))
    restored_images = {}
    reconstructions = {}
    previous_mse = float("inf")
    for k in ranks:
        # 한 그림에서 여러 k를 비교하므로 같은 분해의 앞부분으로 각 복원을 계산합니다.
        factors = (u[:, :k], singular_values[:k], vt[:k, :])
        restored = restore_image_svd(*factors)
        # 표시 범위 밖 값을 잘라내지 않은 수학적 저차수 복원값으로 오차를 계산합니다.
        mse = float(np.mean((image - restored) ** 2))
        maximum_error = float(np.max(np.abs(image - restored)))
        stored_scalars = int(k * (sum(image.shape) + 1))
        factor_bytes = int(sum(factor.nbytes for factor in factors))
        assert mse <= previous_mse + 1e-12, "k 증가에 따라 복원 MSE가 감소해야 합니다."
        previous_mse = mse
        reconstructions[str(k)] = {
            "k": int(k), "mse": mse, "max_absolute_error": maximum_error,
            "stored_scalars": stored_scalars, "scalar_ratio": float(stored_scalars / image.size),
            "factor_bytes": factor_bytes,
        }
        restored_images[str(k)] = restored
    metrics = {
        "image_shape": list(image.shape), "original_scalars": int(image.size),
        "max_rank": int(min(image.shape)), "factor_dtype": "float64",
        "original_float64_bytes": int(image.nbytes),
        "public_api_compact_factors": compact_api, "reconstructions": reconstructions,
    }
    return metrics, restored_images


def _render_svd_comparison(image, output_path, reference_image=None):
    """필수 이미지와 선택적인 64×64 참고 이미지를 그려 두 크기의 지표를 반환합니다."""
    configure_plotting()
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 100:
        raise ValueError("필수 이미지는 각 변 길이가 최소 100인 흑백 배열이어야 합니다.")
    primary, primary_restored = _svd_experiment(image, (10, 50, 100))
    experiments = [("Required", image, primary, primary_restored)]
    reference = None
    if reference_image is not None:
        reference_image = np.asarray(reference_image, dtype=float)
        if reference_image.shape != (64, 64):
            raise ValueError("참고 이미지는 shape (64, 64)의 흑백 배열이어야 합니다.")
        reference, reference_restored = _svd_experiment(reference_image, (10, 50, 64))
        experiments.append(("Reference", reference_image, reference, reference_restored))
    rows = len(experiments)
    fig, axes = plt.subplots(rows, 4, figsize=(14, 4.9 * rows), squeeze=False,
                             constrained_layout=True)
    for row, (label, original, metrics, restored_images) in enumerate(experiments):
        axes[row, 0].imshow(original, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row, 0].set_title(
            f"{label}: {original.shape[0]} x {original.shape[1]}\nOriginal\n{metrics['original_scalars']:,} scalars", fontsize=11)
        for ax, (key, result) in zip(axes[row, 1:], metrics["reconstructions"].items()):
            full_rank = result["k"] == metrics["max_rank"]
            rank_label = f"k = {key}" + (" (full rank)" if full_rank else "")
            ax.imshow(restored_images[key], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{rank_label}\nMSE = {result['mse']:.3e}\n"
                         f"{result['stored_scalars']:,} scalars ({result['scalar_ratio']:.1%})", fontsize=11)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("SVD image reconstruction: rank, detail, and storage", fontsize=15)
    note = "Stored scalars = k (height + width + 1). Percentages compare scalar counts, not PNG bytes."
    if reference is not None:
        note += "\n64 x 64: k <= 64, so k = 100 is impossible. Full-rank factors can exceed the original scalar count."
    fig.supxlabel(note, fontsize=10)
    save_figure(fig, output_path)
    return primary, reference


def visualize_svd_compression(image, output_path, *, reference_image=None):
    """필수 k=10·50·100 복원을 그리고 기존 형식의 필수 이미지별 지표를 반환합니다.

    reference_image에 64×64 흑백 이미지를 전달하면 같은 Figure의 아래 행에
    원본과 k=10·50·64 복원을 추가합니다. 64×64에서는 k=100을 사용할 수 없습니다.
    반환값은 항상 필수 이미지의 {"10": 지표, "50": 지표, "100": 지표}입니다.
    """
    primary, _ = _render_svd_comparison(image, output_path, reference_image)
    return primary["reconstructions"]


def _load_grayscale_image(path, expected_shape):
    """배포본의 단일 채널 PNG를 읽고 누락·크기·채널 오류를 명확히 알립니다."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"필수 입력 이미지가 없습니다: {path.name}. 배포본의 data/{path.name}을 복원하세요.")
    image = plt.imread(path)
    if image.ndim != 2 or image.shape != expected_shape:
        raise ValueError(f"{path.name}은 shape {expected_shape}의 단일 채널 흑백 PNG여야 합니다.")
    return np.asarray(image, dtype=float)


def run_demo(output_dir):
    """선형대수 필수 실험을 실행하고 그림과 수치 검증 결과를 생성합니다."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)
    transformations = visualize_transformations(output_dir / "01_matrix_transforms.png")
    # 방금 가로로 늘린 점이 고유벡터입니다. S @ (1, 0) = (2, 0) = 2 × (1, 0).
    scale = np.array(transformations["scaling"]["matrix"])
    horizontal = np.array([1, 0])
    stretched = scale @ horizontal
    scale_eigenvalue, _, _ = power_iteration(scale)
    assert np.array_equal(stretched, 2 * horizontal) and np.isclose(scale_eigenvalue, 2)
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    value, vector, iterations = power_iteration(matrix)
    # np.linalg.eig는 직접 구현 결과의 검증에만 사용합니다.
    reference_values, reference_vectors = np.linalg.eig(matrix)
    dominant_index = int(np.argmax(np.abs(reference_values)))
    reference = float(reference_values[dominant_index])
    reference_vector = reference_vectors[:, dominant_index]
    if np.dot(vector, reference_vector) < 0:
        reference_vector = -reference_vector
    eigenvalue_error = abs(value - reference) / abs(reference)
    residual = float(np.linalg.norm(matrix @ vector - value * vector))
    assert eigenvalue_error <= 0.05, "Power Iteration 고유값 오차가 5%를 넘었습니다."
    # 작은 대각선 이미지의 두 성분을 같은 공개 함수로 실제 복원합니다.
    tiny_image = np.array([[8, 0], [0, 4]])
    tiny_rank_one = restore_image_svd(*compress_image_svd(tiny_image, 1))
    tiny_rank_two = restore_image_svd(*compress_image_svd(tiny_image, 2))
    assert np.allclose(tiny_rank_one, [[8, 0], [0, 0]]) and np.allclose(tiny_rank_two, tiny_image)
    # 공개 사진에서 준비한 단일 채널 PNG를 그대로 사용합니다.
    data_dir = Path(__file__).resolve().parents[1] / "data"
    image = _load_grayscale_image(data_dir / "svd_sample.png", (256, 256))
    reference_image = _load_grayscale_image(data_dir / "svd_sample_64.png", (64, 64))
    svd_metrics, reference_metrics = _render_svd_comparison(
        image, output_dir / "02_svd_compression.png", reference_image)
    svd = svd_metrics["reconstructions"]
    reference_full_rank = reference_metrics["reconstructions"]["64"]
    full_rank_restored = bool(reference_full_rank["max_absolute_error"] <= 1e-12)
    compact_api = bool(svd_metrics["public_api_compact_factors"]
                       and reference_metrics["public_api_compact_factors"])
    assert full_rank_restored, "64×64의 k=64 복원이 원본과 계산 정밀도 안에서 일치해야 합니다."
    assert compact_api, "공개 압축 함수는 독립적인 최소 크기 배열을 반환해야 합니다."
    return {
        "transformations": transformations,
        "power_iteration_integer": {
            "matrix": scale.tolist(), "vector": horizontal.tolist(),
            "transformed": stretched.tolist(), "eigenvalue": scale_eigenvalue,
        },
        "svd_integer": {
            "image": tiny_image.tolist(), "rank_1": tiny_rank_one.tolist(),
            "rank_2": tiny_rank_two.tolist(),
        },
        "power_iteration": {
            "matrix": matrix.tolist(), "eigenvalue": value, "eigenvector": vector.tolist(),
            "iterations": iterations, "reference_eigenvalue": reference,
            "reference_eigenvector": reference_vector.tolist(),
            "relative_error": float(eigenvalue_error), "residual_norm": residual,
            "within_five_percent": bool(eigenvalue_error <= 0.05),
        },
        "svd": svd_metrics,
        "svd_reference": reference_metrics,
        "checks": {
            "rotation_area_within_one_percent": transformations["rotation"]["within_one_percent"],
            "scaling_area_within_one_percent": transformations["scaling"]["within_one_percent"],
            "shear_area_within_one_percent": transformations["shear"]["within_one_percent"],
            "power_iteration_within_five_percent": bool(eigenvalue_error <= 0.05),
            "svd_mse_decreases_with_k": bool(svd["10"]["mse"] >= svd["50"]["mse"] >= svd["100"]["mse"]),
            "svd_reference_full_rank_restores": full_rank_restored,
            "svd_public_api_owns_compact_memory": compact_api,
        },
        "figures": ["01_matrix_transforms.png", "02_svd_compression.png"],
    }
