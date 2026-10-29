"""MetroPT-3 신호 해석용 함수: 운전 상태 라벨, 구간 찾기, 상태별 집계, 사건 기준 정렬."""

import numpy as np
import pandas as pd

STATE_ORDER = ["정지", "무부하", "부하", "기타"]


# 이름 뜻: label(이름표 붙이기) + state(운전 상태) → 행마다 정지/무부하/부하/기타를 붙인다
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


# 이름 뜻: find(찾기) + runs(연속 구간) → 조건이 끊기지 않고 이어진 구간을 찾는다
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


# 이름 뜻: absorb(흡수하다) + short(짧은) + runs(연속 구간) → 짧게 끊긴 0/1 깜빡임을 앞뒤 구간 값으로 메운다
def absorb_short_runs(
    ts: pd.Series, s: pd.Series, min_rows: int = 2, max_gap_s: float = 60
) -> pd.Series:
    """0/1 신호 s에서 min_rows행 미만인 구간(깜빡임)을 이전 유지 구간 값으로 바꿔 새 Series로 반환.

    구간 = 같은 값이 이어진 행 묶음이며, 인접 행 간격이 max_gap_s초를 넘으면 끊는다(find_runs와 같은 규칙).
    앞쪽 유지 구간이 같은 덩어리(간격으로 나뉜 단위)에 없으면 뒤쪽 유지 구간 값을 쓰고,
    덩어리 전체가 짧은 구간뿐이면 그대로 둔다. 간격 너머로는 채우지 않는다.
    ts는 시간순 정렬을 가정한다. s와 index·name·dtype이 같고 원본은 바꾸지 않는다. ts와 s의 index가 다르면 ValueError.
    """
    if not ts.index.equals(s.index):
        raise ValueError("ts와 s의 index가 다르다")
    v = s.to_numpy()
    t = ts.to_numpy()
    n = len(v)
    if n == 0:
        return s.copy()

    # 행 i-1 -> i 간격이 max_gap_s 초과이면 끊김 (첫 행은 끊김)
    broken = np.ones(n, dtype=bool)
    broken[1:] = (t[1:] - t[:-1]) / np.timedelta64(1, "s") > max_gap_s
    new_run = broken.copy()
    new_run[1:] |= v[1:] != v[:-1]
    run_start = np.flatnonzero(new_run)  # 구간별 첫 행 위치
    k = len(run_start)
    run_id = np.cumsum(new_run) - 1
    length = np.bincount(run_id, minlength=k)
    keep = length >= min_rows

    # 구간이 속한 덩어리(간격 기준)의 첫·끝 구간 번호
    seg_id = np.cumsum(broken[run_start]) - 1
    seg_first = np.flatnonzero(broken[run_start])[seg_id]
    seg_last = np.r_[np.flatnonzero(broken[run_start])[1:] - 1, k - 1][seg_id]

    idx = np.arange(k)
    prev_kept = np.maximum.accumulate(np.where(keep, idx, -1))  # 자기 이전(포함) 가장 가까운 유지 구간
    next_kept = np.minimum.accumulate(np.where(keep, idx, k)[::-1])[::-1]  # 자기 이후(포함) 가장 가까운 유지 구간
    prev_ok = prev_kept >= seg_first
    next_ok = next_kept <= seg_last
    src = np.where(keep, idx, np.where(prev_ok, prev_kept, np.where(next_ok, next_kept, idx)))

    out = v[run_start][src][run_id]
    return pd.Series(out, index=s.index, name=s.name, dtype=s.dtype)


# 이름 뜻: frozen(얼어붙은) + mask(표시 배열) → 센서 값이 계속 똑같은 기록 정지 구간을 표시한다
def frozen_mask(
    df: pd.DataFrame,
    cols: list[str],
    min_s: float = 600,
    time_col: str = "timestamp",
    max_gap_s: float = 60,
) -> pd.Series:
    """cols가 모두 직전 행과 정확히 같은 행(첫 행 제외)이 min_s초 이상 이어진 구간의 행을 True로 표시.

    구간은 find_runs(max_gap_s)로 찾고 duration_s(첫 같은 행~마지막 행)가 min_s 이상이면 얼어붙은 것으로 본다.
    구간 직전 행은 마지막 실제 측정값이라 False로 둔다. df는 time_col 기준 정렬을 가정한다.
    index는 df와 같고 이름은 "frozen"인 bool Series를 반환한다.
    """
    same = df[cols].diff().eq(0).all(axis=1)  # 첫 행은 diff가 NaN이라 False
    t = df[time_col]
    runs = find_runs(t, same, max_gap_s)
    runs = runs[runs["duration_s"] >= min_s]
    _, pos, _ = _run_rows(t.to_numpy(), runs)
    out = np.zeros(len(df), dtype=bool)
    out[pos] = True
    return pd.Series(out, index=df.index, name="frozen")


# 이름 뜻: value(값) + by_state(상태별) → 운전 상태별로 센서 값을 요약한다
def value_by_state(
    df: pd.DataFrame, cols: list[str], state: pd.Series, agg: str = "mean"
) -> pd.DataFrame:
    """상태별로 cols를 agg로 집계하고 '행 수' 컬럼을 덧붙인다. 행 = 상태."""
    out = df[cols].groupby(state, observed=False).agg(agg)
    out["행 수"] = state.value_counts().reindex(out.index).astype("int64")
    return out


# 이름 뜻: align(줄 세우기) + to_events(사건 기준) → 사건 시각을 0초로 두고 앞뒤 데이터를 모은다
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


# 이름 뜻: run(구간) + rows(행) → 각 구간에 속한 행 위치를 펼친다 (내부용)
def _run_rows(t: np.ndarray, runs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """각 구간 [start, end]에 드는 행 위치를 한 번에 펼쳐 (run_id, pos, n_per_run)을 반환."""
    lo = np.searchsorted(t, runs["start"].to_numpy(), side="left")
    hi = np.searchsorted(t, runs["end"].to_numpy(), side="right")
    n = np.maximum(hi - lo, 0)
    run_id = np.repeat(np.arange(len(runs)), n)
    pos = np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return run_id, pos, n


# 이름 뜻: summarize(요약) + runs(연속 구간) → 구간마다 센서 값의 최소·최대·중앙값 등을 붙인다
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


# 이름 뜻: drop(하락) + rate(속도) → 구간마다 압력이 1분에 얼마나 떨어지는지 구한다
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


# 이름 뜻: daily(일별) + ops(operations, 운전) → 하루 단위 운전 요약(기록 시간, 부하율 등)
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


# 이름 뜻: daily(일별) + leak(누설) + indicators(지표) → 하루 단위 누설 지표 4개를 계산한다
def daily_leak_indicators(
    df: pd.DataFrame,
    comp_col: str = "COMP",
    pressure_col: str = "TP3",
    time_col: str = "timestamp",
    night_hours: tuple[int, int] = (0, 5),
    min_idle_s: float = 300,
    max_gap_s: float = 60,
) -> pd.DataFrame:
    """일별 누설 지표: 기록_h, 부하율, 시간당_부하횟수, 충전시간_초, 새벽_압력하강_bar분, 새벽_구간수, 부하주기수, 최장부하_분.

    df는 time_col 기준 정렬을 가정한다. 모든 지표는 값이 클수록 누설이 심한 방향이다.
    충전시간_초 = 부하(COMP==0) 구간 길이 평균. 최장부하_분 = 같은 구간 길이 최댓값(분), 참고용(판정 지표 아님).
    새벽_압력하강_bar분 = 시작 hour가 night_hours
    (양끝 포함)이고 min_idle_s 이상인 무생산(COMP==1) 구간의 압력 하강 속도(-기울기, 양수=빠지는 중) 중앙값.
    구간은 시작 날짜로 묶는다. 구간이 없는 날은 지표 NaN, 개수 0.
    """
    ops = daily_ops(df, comp_col, time_col, max_gap_s)
    ts = df[time_col]
    out = ops[["기록_h", "부하율", "시간당_부하진입"]].rename(
        columns={"시간당_부하진입": "시간당_부하횟수"}
    )

    # 부하 구간(충전): 시작 날짜별 길이 평균·최댓값과 개수
    load = find_runs(ts, df[comp_col] == 0, max_gap_s)
    g = load["duration_s"].groupby(load["start"].dt.floor("D"))
    out["충전시간_초"] = g.mean().reindex(out.index)
    out["최장부하_분"] = g.max().reindex(out.index) / 60  # 초 → 분
    out["부하주기수"] = g.size().reindex(out.index).fillna(0).astype("int64")

    # 새벽 무생산 구간: min_idle_s 이상, 시작 hour가 night_hours 범위(양끝 포함)
    idle = find_runs(ts, df[comp_col] == 1, max_gap_s)
    hour = idle["start"].dt.hour
    idle = idle[
        (idle["duration_s"] >= min_idle_s) & (hour >= night_hours[0]) & (hour <= night_hours[1])
    ]
    fall = -drop_rate(df, idle, pressure_col, time_col)  # bar/분, 양수 = 압력이 빠지는 속도
    g = fall.groupby(idle["start"].dt.floor("D"))
    out["새벽_압력하강_bar분"] = g.median().reindex(out.index)
    out["새벽_구간수"] = g.size().reindex(out.index).fillna(0).astype("int64")

    return out[
        ["기록_h", "부하율", "시간당_부하횟수", "충전시간_초", "새벽_압력하강_bar분", "새벽_구간수", "부하주기수", "최장부하_분"]
    ]


# 이름 뜻: cycle(주기) + table(표) → 부하 구간 하나를 한 행으로 두고 부하와 그 뒤 비부하 구간을 요약한다
def cycle_table(
    df: pd.DataFrame,
    comp_col: str = "COMP",
    current_col: str = "Motor_current",
    pressure_col: str = "TP3",
    time_col: str = "timestamp",
    max_gap_s: float = 60,
    off_max: float = 0.5,
    idle: tuple[float, float] = (3.5, 4.5),
    min_stop_rows: int = 3,
    long_load_s: float = 3600,
    low_start_bar: float = 7.0,
) -> pd.DataFrame:
    """부하(COMP==0) 구간 하나 + 다음 부하 시작 전까지의 비부하 구간을 한 행(주기)으로 요약한다.

    df는 time_col 기준 정렬을 가정하고 원본은 바꾸지 않는다. 컬럼 이름은 pressure_col과 무관하게 TP3_*로 고정.
    완결 = 다음 부하 구간이 있고, 이 부하 시작~다음 부하 시작 사이 인접 행 간격이 모두 max_gap_s 이하.
    부하_s = 부하 마지막 행 다음 행의 시각 - 부하 시작(그 행이 마지막 부하 행과 max_gap_s 이내일 때),
    아니면(다음 행이 없거나 간격이 큼) 부하 끝-시작 + df 표본 간격 중앙값(초).
    무부하_s/정지_s/기타_s = 비부하 구간 행별 머문 시간(다음 행 시각 - 이 행 시각, 초)의 상태별 합
    (label_state(comp=...) 기준). 비생산_s = 다음 부하 시작 - (부하 시작 + 부하_s). 미완결 주기는 이 값들이 NaN.
    TP3_시작/끝/다음시작 = 부하 첫 행/마지막 행/다음 부하 첫 행의 압력(bar). 충전속도_bar분 = (끝-시작)/(부하_s/60).
    정지_하강_bar분 = 정지 상태 행의 압력-시간(분) 최소제곱 기울기의 부호를 뒤집은 값(양수 = 압력 하강),
    압력 NaN 행은 빼고 min_stop_rows행 미만이면 NaN. 비생산_하강_bar분 = (끝-다음시작)/(비생산_s/60).
    장시간부하 = 부하_s >= long_load_s, 저압시작 = TP3_시작 < low_start_bar. 부하가 없으면 빈 표.
    """
    cols = [
        "start", "next_start", "완결", "부하_s", "무부하_s", "정지_s", "기타_s", "비생산_s",
        "TP3_시작", "TP3_끝", "TP3_다음시작", "충전속도_bar분", "정지_하강_bar분",
        "비생산_하강_bar분", "장시간부하", "저압시작",
    ]
    ts = df[time_col]
    t = ts.to_numpy()
    n = len(t)
    runs = find_runs(ts, df[comp_col] == 0, max_gap_s)
    k = len(runs)
    if k == 0:
        dtypes = {c: "float64" for c in cols}
        dtypes.update({"start": ts.dtype, "next_start": ts.dtype, "완결": "bool", "장시간부하": "bool", "저압시작": "bool"})
        return pd.DataFrame({c: pd.Series(dtype=dtypes[c]) for c in cols})

    one_s = np.timedelta64(1, "s")
    p = df[pressure_col].to_numpy(dtype=float)
    first = np.searchsorted(t, runs["start"].to_numpy(), side="left")  # 부하 첫 행 위치
    last = np.searchsorted(t, runs["end"].to_numpy(), side="right") - 1  # 부하 마지막 행 위치
    nxt = np.r_[first[1:], -1]  # 다음 부하 첫 행 위치 (마지막 주기는 -1)
    has_next = nxt >= 0
    nxt0 = np.maximum(nxt, 0)  # 인덱싱용 (has_next가 False인 곳은 값을 쓰지 않는다)

    # 완결: 다음 부하가 있고 first~nxt 사이에 max_gap_s 초과 간격이 없다
    bad = np.zeros(n, dtype=bool)
    bad[1:] = (t[1:] - t[:-1]) / one_s > max_gap_s  # bad[j] = 행 j-1 -> j 가 끊김
    cum_bad = np.cumsum(bad)
    complete = has_next & (cum_bad[nxt0] - cum_bad[first] == 0)  # first+1..nxt 의 끊김 수

    # 부하_s: 마지막 부하 행 다음 행 시각 기준, 간격이 크거나 다음 행이 없으면 표본 간격 중앙값(초)으로 보정
    step = np.median((t[1:] - t[:-1]) / one_s) if n > 1 else np.nan
    after = np.minimum(last + 1, n - 1)
    near = (last + 1 < n) & ((t[after] - t[last]) / one_s <= max_gap_s)
    load_s = np.where(near, (t[after] - t[first]) / one_s, (t[last] - t[first]) / one_s + step)

    # 비부하 구간 [last+1, nxt) 행별 머문 시간을 상태별로 합산 (완결 주기만)
    state = label_state(df[current_col], off_max, idle, comp=df[comp_col]).to_numpy()
    cyc = np.flatnonzero(complete)
    stretch = pd.DataFrame({"start": t[last[cyc] + 1], "end": t[nxt[cyc] - 1]})
    sid, pos, _ = _run_rows(t, stretch)
    cid = cyc[sid]  # 행이 속한 주기 번호
    dwell = (t[pos + 1] - t[pos]) / one_s  # 비부하 구간 다음에는 항상 행(최소 다음 부하 시작)이 있다
    st = state[pos]
    by_state = {s: np.bincount(cid, np.where(st == s, dwell, 0.0), k) for s in ("무부하", "정지", "기타")}

    # 정지 상태 행의 압력 기울기(drop_rate와 같은 최소제곱), t는 부하 시작 기준 분
    y = p[pos]
    use = (st == "정지") & ~np.isnan(y)
    cu, yu = cid[use], y[use]
    tu = (t[pos[use]] - t[first[cu]]) / np.timedelta64(1, "m")
    cnt = np.bincount(cu, minlength=k)
    s_t, s_y = np.bincount(cu, tu, k), np.bincount(cu, yu, k)
    s_ty, s_tt = np.bincount(cu, tu * yu, k), np.bincount(cu, tu * tu, k)
    den = cnt * s_tt - s_t**2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((cnt >= min_stop_rows) & (den > 0), (cnt * s_ty - s_t * s_y) / den, np.nan)

    nan = np.full(k, np.nan)
    start_t = t[first]
    next_t = np.where(complete, t[nxt0], np.datetime64("NaT"))
    idle_off = np.where(complete, (next_t - start_t) / one_s - load_s, nan)  # 비생산_s (초)
    p_start, p_end = p[first], p[last]
    p_next = np.where(complete, p[nxt0], nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        charge = (p_end - p_start) / (load_s / 60)  # bar/분
        idle_drop = (p_end - p_next) / (idle_off / 60)  # bar/분
    out = pd.DataFrame(
        {
            "start": start_t,
            "next_start": next_t,
            "완결": complete,
            "부하_s": load_s,
            "무부하_s": np.where(complete, by_state["무부하"], nan),
            "정지_s": np.where(complete, by_state["정지"], nan),
            "기타_s": np.where(complete, by_state["기타"], nan),
            "비생산_s": idle_off,
            "TP3_시작": p_start,
            "TP3_끝": p_end,
            "TP3_다음시작": p_next,
            "충전속도_bar분": charge,
            "정지_하강_bar분": np.where(complete, -slope, nan),
            "비생산_하강_bar분": idle_drop,
            "장시간부하": load_s >= long_load_s,
            "저압시작": p_start < low_start_bar,
        }
    )
    return out[cols]


# 이름 뜻: daily(일별) + cycle(주기) + indicators(지표) → 주기 표를 날짜별로 묶어 누설 지표 4개와 주기수를 만든다
def daily_cycle_indicators(
    ct: pd.DataFrame,
    min_cycles: int = 10,
    normal_start: tuple[float, float] = (7.8, 8.5),
    hours: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """cycle_table 결과를 시작 날짜(index 이름 "day")별로 묶은 일별 지표: 정지_하강_bar분, 충전속도_bar분, 주기_분, 무정지_비율, 주기수.

    ct는 바꾸지 않는다. hours=(h0, h1)이면 시작 hour가 h0~h1(양끝 포함)인 주기만 쓴다.
    사용 주기 = 완결 & ~장시간부하 & ~저압시작. 지표는 사용 주기 기준:
    정지_하강_bar분(bar/분) = 정지_하강_bar분 중앙값(NaN 제외), 주기_분 = (next_start - start) 중앙값(분),
    무정지_비율 = 정지_s == 0인 주기의 비율, 주기수 = 사용 주기 개수(int64).
    충전속도_bar분(bar/분)만 사용 주기 대신 ~장시간부하 & TP3_시작이 normal_start(bar, 양끝 포함) 안인 주기의 중앙값.
    주기수 < min_cycles인 날은 지표 4개가 NaN(행과 주기수는 유지).
    나쁜 방향(누설이 심할수록): 정지_하강 ↑, 충전속도 ↓, 주기_분 ↓, 무정지_비율 ↑.
    """
    cols = ["정지_하강_bar분", "충전속도_bar분", "주기_분", "무정지_비율"]
    if hours is not None:
        hour = ct["start"].dt.hour
        ct = ct[(hour >= hours[0]) & (hour <= hours[1])]
    day = ct["start"].dt.floor("D").rename("day")
    days = pd.Index(day.unique()).sort_values().rename("day")

    usable = ct["완결"] & ~ct["장시간부하"] & ~ct["저압시작"]
    u = ct[usable]
    gu = u.groupby(day[usable])
    cycle_min = (u["next_start"] - u["start"]) / pd.Timedelta(minutes=1)  # 분
    no_stop = (u["정지_s"] == 0).astype(float)

    charge_ok = ~ct["장시간부하"] & ct["TP3_시작"].between(normal_start[0], normal_start[1])
    charge = ct.loc[charge_ok, "충전속도_bar분"].groupby(day[charge_ok]).median()

    out = pd.DataFrame(
        {
            "정지_하강_bar분": gu["정지_하강_bar분"].median(),
            "충전속도_bar분": charge,
            "주기_분": cycle_min.groupby(day[usable]).median(),
            "무정지_비율": no_stop.groupby(day[usable]).mean(),
            "주기수": gu.size(),
        }
    ).reindex(days)
    out["주기수"] = out["주기수"].fillna(0).astype("int64")
    out.loc[out["주기수"] < min_cycles, cols] = np.nan
    out.index.name = "day"
    return out[cols + ["주기수"]]


# 이름 뜻: normal(정상) + range(범위) → 기준 구간 일별 값으로 지표별 정상 상한을 계산한다
def normal_range(
    daily: pd.DataFrame, cols: list[str], q: float = 0.95
) -> pd.DataFrame:
    """지표별 기준_일수, 중앙값, 상한(q 분위수)을 돌려준다. NaN은 뺀다. index 이름은 "지표"."""
    rows = {}
    for col in cols:
        v = daily[col].dropna()
        rows[col] = {"기준_일수": int(len(v)), "중앙값": v.median(), "상한": v.quantile(q)}
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["기준_일수", "중앙값", "상한"])
    out["기준_일수"] = out["기준_일수"].astype("int64")
    out.index.name = "지표"
    return out


# 이름 뜻: flag(표시하기) + out_of_range(범위를 벗어난) → 날짜·지표별로 정상/초과/보류를 표시한다
def flag_out_of_range(
    daily: pd.DataFrame,
    limits: pd.DataFrame,
    min_count: dict[str, tuple[str, int]],
) -> pd.DataFrame:
    """날짜·지표별 판정(category: 정상, 초과, 보류)을 돌려준다. 보류가 초과보다 우선.

    보류 = 값 NaN 또는 min_count의 구간 수 < 최소 개수. 그 외 값 > limits["상한"]이면 초과.
    min_count에 없는 지표는 개수 조건 없이 판정한다. 없는 컬럼은 KeyError(컬럼 이름 포함).
    """
    cats = ["정상", "초과", "보류"]
    out = {}
    for col in limits.index:
        if col not in daily.columns:
            raise KeyError(f"daily에 지표 컬럼이 없음: {col}")
        v = daily[col]
        hold = v.isna()
        if col in min_count:
            cnt_col, n_min = min_count[col]
            if cnt_col not in daily.columns:
                raise KeyError(f"daily에 구간 수 컬럼이 없음: {cnt_col}")
            hold = hold | (daily[cnt_col] < n_min)
        label = pd.Series("정상", index=daily.index, dtype=object)
        label[v > limits.loc[col, "상한"]] = "초과"
        label[hold] = "보류"
        out[col] = pd.Categorical(label, categories=cats)
    return pd.DataFrame(out, index=daily.index, columns=list(limits.index))
