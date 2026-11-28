"""정수 예제로 중심차분, 연쇄법칙, 경사하강법 한 걸음을 연결합니다."""

import numpy as np

from src.calculus import numerical_derivative
from src.optimizer import VanillaGD


def predict(w1, w2):
    """고정 입력 (1, 2)에 두 가중치를 곱해 숫자 하나를 예측합니다."""
    return w1 * 1 + w2 * 2


def loss(w1, w2):
    """정답 8인 샘플 하나의 제곱오차를 구합니다."""
    return (predict(w1, w2) - 8) ** 2


def main():
    """기울기를 두 방법으로 대조하고 같은 가중치에서 실제로 한 걸음 이동합니다."""
    w1, w2 = 1, 1
    prediction = predict(w1, w2)
    print(f"시작  가중치 ({w1}, {w2}), 예측 {prediction}, 손실 {loss(w1, w2)}")

    # 2장 원리: 한 가중치만 양옆으로 1씩 바꿉니다. 이 이차식에서는 중심차분이 정확합니다.
    slope_w1 = numerical_derivative(lambda w: loss(w, w2), w1, h=1)
    slope_w2 = numerical_derivative(lambda w: loss(w1, w), w2, h=1)
    print(f"중심차분  첫 가중치의 기울기 {slope_w1:g}, 둘째 가중치의 기울기 {slope_w2:g}")

    # 3장 원리: 손실을 예측으로 미분한 값에, 각 가중치 앞에 곱해진 입력을 곱합니다.
    slope_prediction = 2 * (prediction - 8)
    gradient = np.array([slope_prediction * 1, slope_prediction * 2])
    print(f"연쇄법칙  기울기 ({gradient[0]}, {gradient[1]})")
    assert np.array_equal(gradient, [slope_w1, slope_w2])

    # 4장 원리: 기울기의 1/10을 뺍니다. 5장의 회귀 예처럼 손실은 제곱오차입니다.
    gd = VanillaGD(lr=1 / 10)
    new_w1, new_w2 = gd.step([w1, w2], gradient)
    print(f"이동량  ({new_w1 - w1:+g}, {new_w2 - w2:+g})")
    print(f"도착  가중치 ({new_w1:g}, {new_w2:g}), 예측 {predict(new_w1, new_w2):g}, "
          f"손실 {loss(new_w1, new_w2):g}")
    assert loss(new_w1, new_w2) == 0


if __name__ == "__main__":
    main()
