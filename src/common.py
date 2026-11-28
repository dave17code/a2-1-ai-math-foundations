"""그래프의 공통 스타일과 PNG 저장을 담당한다."""

from pathlib import Path

import matplotlib.pyplot as plt


def configure_plotting():
    """운영체제별 한글 폰트 설치 없이 읽을 수 있는 공통 스타일을 설정한다."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "savefig.facecolor": "white",
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "axes.prop_cycle": plt.cycler(color=["#2563eb", "#ef6c35", "#059669", "#7c3aed"]),
    })


def save_figure(fig, path):
    """Figure를 지정한 경로에 PNG로 저장한 뒤 닫아 메모리를 반환한다."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination
