"""MetroPT-3 시각화 함수."""

import matplotlib.pyplot as plt
import pandas as pd


# 이름 뜻: plot(그리기) + timeseries(시계열) → 기간을 정해 센서 값을 시간축에 그린다
def plot_timeseries(
    df: pd.DataFrame,
    cols: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    time_col: str = "timestamp",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """[start, end] 구간에서 cols를 시간축에 겹쳐 그린다. 결측 구간은 선이 이어지지 않도록 점으로 그린다."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    part = df[df[time_col].between(start, end)]
    for col in cols:
        ax.plot(part[time_col], part[col], ".", markersize=1, label=col)
    ax.set_title(
        f"{', '.join(cols)} ({pd.Timestamp(start):%Y-%m-%d %H:%M} ~ {pd.Timestamp(end):%Y-%m-%d %H:%M})"
    )
    ax.set_xlabel("시각")
    ax.set_ylabel("값")
    ax.legend(markerscale=10, loc="upper right")
    return ax


# 이름 뜻: shade(음영) + windows(기간들) → 고장·정비 같은 기간을 그래프에 음영으로 칠한다
def shade_windows(
    ax: plt.Axes,
    windows: pd.DataFrame,
    start_col: str = "start",
    end_col: str = "end",
    color: str = "tab:red",
    alpha: float = 0.2,
) -> plt.Axes:
    """windows의 각 행([start_col, end_col])을 ax 위에 음영으로 표시한다."""
    for _, row in windows.iterrows():
        ax.axvspan(row[start_col], row[end_col], color=color, alpha=alpha, lw=0)
    return ax


# 이름 뜻: plot(그리기) + event_aligned(사건 기준 정렬) → 사건 전후 평균 모양을 그린다
def plot_event_aligned(
    aligned: pd.DataFrame,
    col: str,
    ax: plt.Axes | None = None,
    label: str | None = None,
) -> plt.Axes:
    """align_to_events 결과에서 rel_s별 col의 중앙값(선)과 25~75% 분위 범위(음영)를 그린다."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    q = aligned.groupby("rel_s")[col].quantile([0.25, 0.5, 0.75]).unstack()
    (line,) = ax.plot(q.index, q[0.5], label=label)
    ax.fill_between(q.index, q[0.25], q[0.75], color=line.get_color(), alpha=0.25, lw=0)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_title(f"{col} 사건 기준 정렬 (중앙값, 25~75%)")
    ax.set_xlabel("사건 기준 시간(초)")
    ax.set_ylabel(col)
    if label is not None:
        ax.legend(loc="upper right")
    return ax
