"""MetroPT-3 신호 해석용 함수: 운전 상태 라벨, 구간 찾기, 상태별 집계, 사건 기준 정렬."""

import numpy as np
import pandas as pd

STATE_ORDER = ["정지", "무부하", "부하", "기타"]


def label_state(
    current: pd.Series,
    off_max: float = 0.5,
    idle: tuple[float, float] = (3.5, 4.5),
    load: tuple[float, float] = (5.5, 6.5),
    *,
    comp: pd.Series | None = None,
) -> pd.Series:
    """모터 전류(A)로 운전 상태를 붙인다. 정지(<=off_max)/무부하(idle 범위)/부하(load 범위)/기타. category 반환.

    comp(COMP 신호, 0일 때 부하)를 주면 부하는 comp==0으로 판정하고(전류 무관, NaN이어도 부하)
    load 인자는 쓰지 않는다. comp==1일 때만 전류로 정지/무부하를 가르고 나머지는 기타.
    comp와 current의 index가 다르면 ValueError.
    """
    cur = current.to_numpy(dtype=float)
    if comp is not None:
        if not comp.index.equals(current.index):
            raise ValueError("comp와 current의 index가 다르다")
        c = comp.to_numpy(dtype=float)
        # np.select는 앞 조건 우선이라 comp==0이 가장 먼저. comp NaN/기타 값은 모두 False -> "기타"
        conds = [
            c == 0,
            (c == 1) & (cur <= off_max),
            (c == 1) & (cur >= idle[0]) & (cur <= idle[1]),
        ]
        labels = np.select(conds, ["부하", "정지", "무부하"], default="기타")
        return pd.Series(
            pd.Categorical(labels, categories=STATE_ORDER), index=current.index, name=current.name
        )
    # NaN은 모든 조건이 False라서 "기타"가 된다
    conds = [
        cur <= off_max,
        (cur >= idle[0]) & (cur <= idle[1]),
        (cur >= load[0]) & (cur <= load[1]),
    ]
    labels = np.select(conds, STATE_ORDER[:3], default="기타")
    return pd.Series(
        pd.Categorical(labels, categories=STATE_ORDER), index=current.index, name=current.name
    )


def find_runs(ts: pd.Series, mask: pd.Series, max_gap_s: float = 60) -> pd.DataFrame:
    """mask가 연속 True인 구간의 start/end(시각), duration_s(초), n_rows를 반환.

    ts는 시간순 정렬을 가정한다. 인접 행 간격이 max_gap_s초를 넘으면 구간을 끊는다.
    """
    t = ts.to_numpy()
    m = mask.to_numpy(dtype=bool)
    cols = ["start", "end", "duration_s", "n_rows"]
    if len(t) == 0 or not m.any():
        return pd.DataFrame({c: pd.Series(dtype=d) for c, d in zip(
            cols, [ts.dtype, ts.dtype, "float64", "int64"])})

    # 행 i-1 -> i 사이 간격이 max_gap_s 초과인지 (첫 행은 이전 행이 없으므로 끊김으로 취급)
    broken = np.ones(len(t), dtype=bool)
    broken[1:] = (t[1:] - t[:-1]) / np.timedelta64(1, "s") > max_gap_s
    prev_m = np.r_[False, m[:-1]]
    next_m = np.r_[m[1:], False]
    next_broken = np.r_[broken[1:], True]

    starts = np.flatnonzero(m & (~prev_m | broken))
    ends = np.flatnonzero(m & (~next_m | next_broken))
    start_t, end_t = t[starts], t[ends]
    return pd.DataFrame(
        {
            "start": start_t,
            "end": end_t,
            "duration_s": (end_t - start_t) / np.timedelta64(1, "s"),
            "n_rows": ends - starts + 1,
        }
    )


def value_by_state(
    df: pd.DataFrame, cols: list[str], state: pd.Series, agg: str = "mean"
) -> pd.DataFrame:
    """상태별로 cols를 agg로 집계하고 '행 수' 컬럼을 덧붙인다. 행 = 상태."""
    out = df[cols].groupby(state, observed=False).agg(agg)
    out["행 수"] = state.value_counts().reindex(out.index).astype("int64")
    return out


def align_to_events(
    df: pd.DataFrame,
    event_times: pd.Series,
    cols: list[str],
    before_s: float,
    after_s: float,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """각 사건 시각의 [-before_s, +after_s] 창 행을 long 형식(event_id, rel_s, cols)으로 쌓는다.

    df는 time_col 기준 정렬을 가정한다. event_id는 event_times의 위치(0부터), rel_s는 10초 단위 반올림.
    """
    t = df[time_col].to_numpy()
    ev = pd.Series(event_times).to_numpy()
    one_s = np.timedelta64(1, "s")
    lo = np.searchsorted(t, ev - np.timedelta64(round(before_s * 1000), "ms"), side="left")
    hi = np.searchsorted(t, ev + np.timedelta64(round(after_s * 1000), "ms"), side="right")
    n = hi - lo
    # 사건별 [lo, hi) 위치를 한 번에 펼친다 (파이썬 루프 없음)
    event_id = np.repeat(np.arange(len(ev)), n)
    offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    pos = np.repeat(lo, n) + offsets
    rel = (t[pos] - ev[event_id]) / one_s
    out = df[cols].iloc[pos].reset_index(drop=True)
    out.insert(0, "rel_s", np.round(rel / 10) * 10)
    out.insert(0, "event_id", event_id)
    return out


def _run_rows(t: np.ndarray, runs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """각 구간 [start, end]에 드는 행 위치를 한 번에 펼쳐 (run_id, pos, n_per_run)을 반환."""
    lo = np.searchsorted(t, runs["start"].to_numpy(), side="left")
    hi = np.searchsorted(t, runs["end"].to_numpy(), side="right")
    n = np.maximum(hi - lo, 0)
    run_id = np.repeat(np.arange(len(runs)), n)
    pos = np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return run_id, pos, n


def summarize_runs(
    df: pd.DataFrame,
    runs: pd.DataFrame,
    cols: list[str],
    aggs: tuple[str, ...] = ("min", "max", "median"),
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """find_runs 결과 runs의 각 구간 [start, end] 행으로 cols를 aggs로 집계해 `{col}_{agg}` 컬럼으로 붙여 반환.

    df는 time_col 기준 정렬을 가정한다. 원본 runs·df는 바꾸지 않는다.
    """
    run_id, pos, _ = _run_rows(df[time_col].to_numpy(), runs)
    sub = df[cols].iloc[pos].reset_index(drop=True)
    g = sub.groupby(run_id)[cols].agg(list(aggs))
    g.columns = [f"{c}_{a}" for c, a in g.columns]
    g = g.reindex(range(len(runs)))
    g.index = runs.index
    return pd.concat([runs, g], axis=1)


def drop_rate(
    df: pd.DataFrame, runs: pd.DataFrame, col: str = "TP3", time_col: str = "timestamp"
) -> pd.Series:
    """각 구간에서 col을 시간(분)에 대한 최소제곱 직선으로 맞춘 기울기(단위/분)를 반환. 떨어지면 음수.

    t는 구간 시작 기준 분. 행이 2개 미만인 구간은 NaN. 인덱스는 runs와 같다.
    """
    t_all = df[time_col].to_numpy()
    run_id, pos, n = _run_rows(t_all, runs)
    starts = runs["start"].to_numpy()
    t = (t_all[pos] - starts[run_id]) / np.timedelta64(1, "m")  # 분
    y = df[col].to_numpy(dtype=float)[pos]
    k = len(runs)
    st = np.bincount(run_id, t, k)
    sy = np.bincount(run_id, y, k)
    sty = np.bincount(run_id, t * y, k)
    stt = np.bincount(run_id, t * t, k)
    num = n * sty - st * sy
    den = n * stt - st**2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((n >= 2) & (den > 0), num / den, np.nan)
    return pd.Series(slope, index=runs.index, name=f"{col}_slope")


def daily_ops(
    df: pd.DataFrame, comp_col: str = "COMP", time_col: str = "timestamp", max_gap_s: float = 60
) -> pd.DataFrame:
    """일별(행 시각의 날짜) 운전 요약: 기록_h, 부하_h, 부하율, 부하진입, 시간당_부하진입.

    각 행이 머문 시간 = 다음 행까지 간격(초). max_gap_s를 넘는 간격과 마지막 행은 0.
    부하는 COMP==0. 부하진입은 COMP 1->0 전환(직전 행과 간격이 max_gap_s 이하일 때만).
    """
    t = df[time_col]
    gap_next = t.diff().shift(-1).dt.total_seconds()
    gap_prev = t.diff().dt.total_seconds()
    dwell = gap_next.where(gap_next <= max_gap_s, 0.0).fillna(0.0)
    comp = df[comp_col]
    load = comp == 0
    enter = (comp.shift() == 1) & load & (gap_prev <= max_gap_s)
    day = t.dt.floor("D")
    out = pd.DataFrame(
        {
            "기록_h": dwell.groupby(day).sum() / 3600,
            "부하_h": dwell.where(load, 0.0).groupby(day).sum() / 3600,
            "부하진입": enter.groupby(day).sum().astype("int64"),
        }
    )
    rec = out["기록_h"].where(out["기록_h"] > 0)
    out["부하율"] = out["부하_h"] / rec
    out["시간당_부하진입"] = out["부하진입"] / rec
    out.index.name = "day"
    return out[["기록_h", "부하_h", "부하율", "부하진입", "시간당_부하진입"]]
