"""src/signals.py 검증 (작은 합성 데이터)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.signals import (
    STATE_ORDER,
    absorb_short_runs,
    align_to_events,
    cycle_table,
    daily_cycle_indicators,
    daily_leak_indicators,
    daily_ops,
    drop_rate,
    find_runs,
    flag_out_of_range,
    frozen_mask,
    label_state,
    normal_range,
    summarize_runs,
    value_by_state,
)


def _ts(n: int, step_s: int = 10, start: str = "2020-01-01") -> pd.Series:
    return pd.Series(pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * step_s, unit="s"))


def test_label_state():
    cur = pd.Series([0.0, 0.5, 4.0, 3.5, 6.0, 6.5, 5.0, 8.0], index=list("abcdefgh"))
    out = label_state(cur)
    assert out.dtype == "category"
    assert list(out.index) == list(cur.index)
    assert list(out) == ["정지", "정지", "무부하", "무부하", "부하", "부하", "기타", "기타"]


def test_label_state_comp_zero_is_load():
    cur = pd.Series([5.2, np.nan, 0.0, 4.0])
    out = label_state(cur, comp=pd.Series([0, 0, 0, 0]))
    assert list(out) == ["부하"] * 4


def test_label_state_comp_one_uses_current():
    cur = pd.Series([0.2, 4.0, 2.0, 6.0, np.nan])
    out = label_state(cur, comp=pd.Series([1, 1, 1, 1, 1]))
    assert list(out) == ["정지", "무부하", "기타", "기타", "기타"]


def test_label_state_comp_nan_or_invalid_is_other():
    cur = pd.Series([0.2, 4.0, 4.0])
    out = label_state(cur, comp=pd.Series([np.nan, np.nan, 2.0]))
    assert list(out) == ["기타", "기타", "기타"]


def test_label_state_comp_index_mismatch_raises():
    cur = pd.Series([0.2, 4.0], index=[0, 1])
    try:
        label_state(cur, comp=pd.Series([1, 1], index=[1, 2]))
    except ValueError:
        return
    raise AssertionError("ValueError가 나야 한다")


def test_label_state_comp_returns_category():
    cur = pd.Series([0.2, 4.0, 6.0], index=list("abc"), name="Motor_current")
    out = label_state(cur, comp=pd.Series([1, 0, 1], index=list("abc")))
    assert out.dtype == "category"
    assert list(out.cat.categories) == STATE_ORDER
    assert list(out.index) == list("abc")
    assert out.name == "Motor_current"


def test_find_runs_basic_and_end_true():
    ts = _ts(8)
    mask = pd.Series([0, 1, 1, 0, 0, 1, 1, 1], dtype=bool)  # 마지막까지 True
    r = find_runs(ts, mask)
    assert list(r.columns) == ["start", "end", "duration_s", "n_rows"]
    assert r["start"].tolist() == [ts[1], ts[5]]
    assert r["end"].tolist() == [ts[2], ts[7]]
    assert r["duration_s"].tolist() == [10, 20]
    assert r["n_rows"].tolist() == [2, 3]


def test_find_runs_split_by_time_gap():
    ts = pd.concat([_ts(3), _ts(3, start="2020-01-01 01:00")], ignore_index=True)
    mask = pd.Series([True] * 6)
    r = find_runs(ts, mask, max_gap_s=60)
    assert r["n_rows"].tolist() == [3, 3]
    assert r["duration_s"].tolist() == [20, 20]
    # 간격 허용치를 크게 하면 하나로 이어진다
    assert len(find_runs(ts, mask, max_gap_s=1e6)) == 1


def test_find_runs_empty():
    ts = _ts(4)
    r = find_runs(ts, pd.Series([False] * 4))
    assert len(r) == 0
    assert list(r.columns) == ["start", "end", "duration_s", "n_rows"]


def test_find_runs_single_row_run():
    ts = _ts(3)
    r = find_runs(ts, pd.Series([True, False, True]))
    assert r["n_rows"].tolist() == [1, 1]
    assert r["duration_s"].tolist() == [0, 0]


def test_value_by_state():
    df = pd.DataFrame({"x": [1.0, 3.0, 10.0, 20.0], "y": [0, 0, 1, 1]})
    state = label_state(pd.Series([0.0, 0.0, 4.0, 4.0]))
    out = value_by_state(df, ["x", "y"], state)
    assert out.loc["정지", "x"] == 2.0
    assert out.loc["무부하", "x"] == 15.0
    assert out.loc["정지", "행 수"] == 2
    assert out.loc["부하", "행 수"] == 0
    assert value_by_state(df, ["x"], state, agg="median").loc["무부하", "x"] == 15.0
    assert "행 수" not in df.columns


def test_align_to_events():
    df = pd.DataFrame({"timestamp": _ts(20), "v": np.arange(20.0)})
    events = pd.Series([df["timestamp"][10], df["timestamp"][1]])
    out = align_to_events(df, events, ["v"], before_s=20, after_s=30)
    assert list(out.columns) == ["event_id", "rel_s", "v"]
    e0 = out[out["event_id"] == 0]
    assert e0["rel_s"].tolist() == [-20, -10, 0, 10, 20, 30]
    assert e0["v"].tolist() == [8, 9, 10, 11, 12, 13]
    e1 = out[out["event_id"] == 1]  # 데이터 앞쪽이 잘린 창
    assert e1["rel_s"].tolist() == [-10, 0, 10, 20, 30]
    # 사건 없음
    assert len(align_to_events(df, pd.Series([], dtype="datetime64[ns]"), ["v"], 10, 10)) == 0


def test_align_to_events_many_events_fast():
    n = 200_000
    df = pd.DataFrame({"timestamp": _ts(n), "v": np.zeros(n)})
    events = df["timestamp"].iloc[100:n - 100:50]  # 약 4000개
    out = align_to_events(df, events, ["v"], 120, 300)
    assert len(out) == len(events) * 43


def test_summarize_runs():
    df = pd.DataFrame({"timestamp": _ts(8), "x": [5.0, 1.0, 3.0, 9.0, 0.0, 2.0, 4.0, 6.0]})
    runs = find_runs(df["timestamp"], pd.Series([0, 1, 1, 1, 0, 1, 1, 0], dtype=bool))
    out = summarize_runs(df, runs, ["x"])
    assert list(out.columns) == list(runs.columns) + ["x_min", "x_max", "x_median"]
    assert out["x_min"].tolist() == [1, 2]
    assert out["x_max"].tolist() == [9, 4]
    assert out["x_median"].tolist() == [3, 3]
    assert "x_min" not in runs.columns
    assert summarize_runs(df, runs, ["x"], aggs=("mean",))["x_mean"].tolist() == [13 / 3, 3]


def test_summarize_runs_many_runs_fast():
    n = 200_000
    df = pd.DataFrame({"timestamp": _ts(n), "x": np.arange(n, dtype=float)})
    runs = find_runs(df["timestamp"], pd.Series(np.arange(n) % 10 < 5))  # 40,000개 구간
    out = summarize_runs(df, runs, ["x"])
    assert len(out) == len(runs) == 20_000
    assert (out["x_max"] - out["x_min"]).eq(4).all()


def test_drop_rate_known_slope():
    n = 30
    ts = _ts(n, step_s=10)
    y = 10.0 - 0.1 * (np.arange(n) * 10 / 60)  # -0.1 bar/분
    df = pd.DataFrame({"timestamp": ts, "TP3": y})
    runs = pd.DataFrame({"start": [ts[0], ts[10], ts[29]], "end": [ts[29], ts[20], ts[29]]})
    r = drop_rate(df, runs)
    assert np.allclose(r.iloc[:2], -0.1)
    assert np.isnan(r.iloc[2])  # 행 1개
    assert r.index.equals(runs.index)


def test_drop_rate_rise_is_positive():
    ts = _ts(10)
    df = pd.DataFrame({"timestamp": ts, "TP3": 0.2 * np.arange(10) * 10 / 60})
    runs = find_runs(ts, pd.Series([True] * 10))
    assert np.allclose(drop_rate(df, runs), 0.2)


def test_daily_ops_subtracts_gap():
    # 1/1 23:59:30 ~ 1/2 00:00:10 은 10초 간격, 이후 1시간 공백
    ts = pd.Series(
        list(pd.Timestamp("2020-01-01 10:00") + pd.to_timedelta(np.arange(7) * 10, unit="s"))
        + list(pd.Timestamp("2020-01-01 12:00") + pd.to_timedelta(np.arange(7) * 10, unit="s"))
    )
    df = pd.DataFrame({"timestamp": ts, "COMP": [1, 1, 0, 0, 0, 1, 1] * 2})
    out = daily_ops(df)
    assert list(out.columns) == ["기록_h", "부하_h", "부하율", "부하진입", "시간당_부하진입"]
    # 각 묶음은 6칸*10초=60초만 인정, 공백(1h50m)과 마지막 행은 0
    assert np.isclose(out["기록_h"].iloc[0], 120 / 3600)
    assert np.isclose(out["부하_h"].iloc[0], 60 / 3600)  # 부하 행 3개*10초*2묶음
    assert np.isclose(out["부하율"].iloc[0], 0.5)
    assert out["부하진입"].iloc[0] == 2
    assert np.isclose(out["시간당_부하진입"].iloc[0], 2 / (120 / 3600))


def test_daily_ops_ignores_entry_across_gap():
    ts = pd.Series(
        [pd.Timestamp("2020-01-01 10:00"), pd.Timestamp("2020-01-01 10:00:10"),
         pd.Timestamp("2020-01-01 11:00"), pd.Timestamp("2020-01-01 11:00:10")]
    )
    df = pd.DataFrame({"timestamp": ts, "COMP": [1, 1, 0, 0]})  # 1->0 이 공백을 가로지름
    assert daily_ops(df)["부하진입"].iloc[0] == 0
    assert daily_ops(df, max_gap_s=1e6)["부하진입"].iloc[0] == 1


def test_daily_ops_splits_days():
    ts = pd.Series(pd.Timestamp("2020-01-01 23:59:40") + pd.to_timedelta(np.arange(4) * 10, unit="s"))
    df = pd.DataFrame({"timestamp": ts, "COMP": [1, 0, 0, 0]})
    out = daily_ops(df)
    assert len(out) == 2
    assert np.isclose(out["기록_h"].iloc[0], 20 / 3600)  # 23:59:40, :50
    assert out["부하진입"].tolist() == [1, 0]


def _leak_df(idle_start: str, idle_min: float, loads_s=(), slope=-0.05) -> pd.DataFrame:
    """idle_start부터 idle_min분 COMP==1(TP3 선형 하강), 이어서 loads_s초짜리 부하 구간들(사이 1행 COMP==1)."""
    t0 = pd.Timestamp(idle_start)
    n = int(idle_min * 6) + 1
    rows = [(t0 + pd.Timedelta(seconds=10 * i), 1, 8.0 + slope * (10 * i / 60)) for i in range(n)]
    t = rows[-1][0]
    for d in loads_s:
        for _ in range(int(d / 10) + 1):
            t += pd.Timedelta(seconds=10)
            rows.append((t, 0, 9.0))
        t += pd.Timedelta(seconds=10)
        rows.append((t, 1, 9.0))
    return pd.DataFrame(rows, columns=["timestamp", "COMP", "TP3"])


def test_daily_leak_night_drop_positive():
    out = daily_leak_indicators(_leak_df("2020-01-01 02:00:00", 6))
    row = out.loc["2020-01-01"]
    assert abs(row["새벽_압력하강_bar분"] - 0.05) < 1e-9
    assert row["새벽_구간수"] == 1


def test_daily_leak_outside_night_is_nan():
    out = daily_leak_indicators(_leak_df("2020-01-01 07:00:00", 6))
    row = out.loc["2020-01-01"]
    assert np.isnan(row["새벽_압력하강_bar분"])
    assert row["새벽_구간수"] == 0


def test_daily_leak_short_idle_excluded():
    out = daily_leak_indicators(_leak_df("2020-01-01 02:00:00", 4))
    row = out.loc["2020-01-01"]
    assert np.isnan(row["새벽_압력하강_bar분"])
    assert row["새벽_구간수"] == 0


def test_daily_leak_charge_time_mean():
    out = daily_leak_indicators(_leak_df("2020-01-01 07:00:00", 1, loads_s=(60, 120, 180)))
    row = out.loc["2020-01-01"]
    assert row["충전시간_초"] == 120
    assert row["부하주기수"] == 3
    assert row["최장부하_분"] == 3.0


def test_daily_leak_charge_time_mean_not_median():
    out = daily_leak_indicators(_leak_df("2020-01-01 07:00:00", 1, loads_s=(60, 60, 300)))
    row = out.loc["2020-01-01"]
    assert row["충전시간_초"] == 140
    assert row["최장부하_분"] == 5.0


def test_daily_leak_columns_and_index():
    df = _leak_df("2020-01-01 02:00:00", 6)
    before = df.copy()
    out = daily_leak_indicators(df)
    assert out.index.name == "day"
    assert list(out.columns) == [
        "기록_h", "부하율", "시간당_부하횟수", "충전시간_초",
        "새벽_압력하강_bar분", "새벽_구간수", "부하주기수", "최장부하_분",
    ]
    pd.testing.assert_frame_equal(df, before)


def test_normal_range_basic():
    daily = pd.DataFrame({"a": list(range(1, 21)) + [np.nan]})
    out = normal_range(daily, ["a"], q=0.95)
    assert out.index.name == "지표"
    assert list(out.columns) == ["기준_일수", "중앙값", "상한"]
    assert out.loc["a", "기준_일수"] == 20
    assert out.loc["a", "중앙값"] == 10.5
    assert out.loc["a", "상한"] == pd.Series(range(1, 21)).quantile(0.95)


def _flag_inputs():
    daily = pd.DataFrame(
        {"x": [5.0, 15.0, np.nan], "n": [10, 10, 10]},
        index=pd.Index(["d1", "d2", "d3"], name="day"),
    )
    limits = pd.DataFrame({"상한": [10.0]}, index=pd.Index(["x"], name="지표"))
    return daily, limits


def test_flag_out_of_range_basic():
    daily, limits = _flag_inputs()
    out = flag_out_of_range(daily, limits, {})
    assert list(out["x"]) == ["정상", "초과", "보류"]


def test_flag_min_count_hold_priority():
    daily, limits = _flag_inputs()
    daily["n"] = [10, 2, 10]
    out = flag_out_of_range(daily, limits, {"x": ("n", 3)})
    assert list(out["x"]) == ["정상", "보류", "보류"]


def test_flag_min_count_ignored_for_unlisted():
    daily, limits = _flag_inputs()
    daily["n"] = [0, 0, 0]
    out = flag_out_of_range(daily, limits, {"other": ("n", 3)})
    assert list(out["x"]) == ["정상", "초과", "보류"]


def test_flag_dtype_order_and_immutable():
    daily = pd.DataFrame({"a": [1.0, 20.0], "b": [30.0, 1.0]}, index=pd.Index(["d1", "d2"], name="day"))
    limits = pd.DataFrame({"상한": [10.0, 10.0]}, index=pd.Index(["b", "a"], name="지표"))
    before = daily.copy()
    out = flag_out_of_range(daily, limits, {})
    assert list(out.columns) == ["b", "a"]
    assert out.index.equals(daily.index)
    for c in out.columns:
        assert isinstance(out[c].dtype, pd.CategoricalDtype)
        assert list(out[c].cat.categories) == ["정상", "초과", "보류"]
    pd.testing.assert_frame_equal(daily, before)


def _absorb(vals, min_rows=2, ts=None, **kw):
    s = pd.Series(vals)
    return list(absorb_short_runs(_ts(len(vals)) if ts is None else ts, s, min_rows, **kw))


def test_absorb_examples():
    assert _absorb([1, 1, 0, 1, 1]) == [1, 1, 1, 1, 1]
    assert _absorb([0, 0, 1, 0, 0]) == [0, 0, 0, 0, 0]
    assert _absorb([1, 1, 0, 1, 0, 1, 1]) == [1] * 7
    assert _absorb([1, 1, 0, 0, 1, 1]) == [1, 1, 0, 0, 1, 1]  # 모두 min_rows 이상이면 그대로


def test_absorb_trailing_short_takes_previous():
    assert _absorb([1, 1, 0, 0, 1]) == [1, 1, 0, 0, 0]


def test_absorb_leading_short_backfilled():
    assert _absorb([0, 1, 1, 1]) == [1, 1, 1, 1]


def test_absorb_all_short_unchanged():
    assert _absorb([0, 1, 0, 1]) == [0, 1, 0, 1]


def test_absorb_min_rows_one_is_noop():
    assert _absorb([1, 0, 1, 0], min_rows=1) == [1, 0, 1, 0]


def test_absorb_gap_not_crossed():
    ts = _ts(6)
    ts.iloc[3:] += pd.Timedelta(seconds=1000)  # 행 2 -> 3 사이 간격
    # 덩어리1 [1,1,0]: 0은 앞 구간 1로, 덩어리2 [1,0,0]: 맨 앞 1은 뒤 구간 0으로 (덩어리1 값 사용 안 함)
    assert _absorb([1, 1, 0, 1, 0, 0], ts=ts) == [1, 1, 1, 0, 0, 0]
    # 덩어리2가 전부 짧은 구간이면 덩어리1 값으로 채우지 않고 그대로 둔다
    assert _absorb([1, 1, 1, 0, 1, 0][:6], ts=ts) == [1, 1, 1, 0, 1, 0]


def test_absorb_gap_splits_equal_values():
    ts = _ts(4)
    ts.iloc[2:] += pd.Timedelta(seconds=1000)
    # 같은 값 1이라도 간격이 있으면 별개 구간 (각 2행 -> 유지)
    assert _absorb([1, 1, 1, 1], ts=ts) == [1, 1, 1, 1]
    # 값이 같아도 간격으로 나뉜 1행 구간은 짧은 구간 취급: 덩어리2 = [0] 하나뿐이라 그대로
    ts2 = _ts(3)
    ts2.iloc[2:] += pd.Timedelta(seconds=1000)
    assert _absorb([1, 1, 0], ts=ts2) == [1, 1, 0]


def test_absorb_dtype_index_name_and_immutable():
    s = pd.Series([1, 1, 0, 1, 1], index=list("abcde"), name="COMP", dtype="int8")
    ts = _ts(5)
    ts.index = s.index
    before = s.copy()
    out = absorb_short_runs(ts, s)
    assert out.dtype == s.dtype and out.name == "COMP" and out.index.equals(s.index)
    assert list(out) == [1] * 5
    pd.testing.assert_series_equal(s, before)


def test_absorb_index_mismatch_raises():
    s = pd.Series([1, 0, 1], index=[0, 1, 2])
    ts = _ts(3)
    ts.index = [5, 6, 7]
    try:
        absorb_short_runs(ts, s)
    except ValueError:
        return
    raise AssertionError("ValueError가 나야 한다")


def _frozen_df(n=10, const_from=3, const_to=9):
    """10초 간격 n행. [const_from, const_to] 행(양끝 포함)이 같은 값(7행)."""
    a = np.arange(n, dtype=float)
    a[const_from : const_to + 1] = 100.0
    return pd.DataFrame({"timestamp": _ts(n), "a": a, "b": np.arange(n, dtype=float) * 0 + 5.0})


def test_frozen_mask_flags_after_first_equal_row():
    df = _frozen_df()  # 행 3~9가 같은 값: 행 3은 실제 측정, 행 4~9가 같은 행(6행, 50초)
    out = frozen_mask(df, ["a"], min_s=50)
    assert out.name == "frozen" and out.dtype == bool and out.index.equals(df.index)
    assert list(out) == [False] * 4 + [True] * 6


def test_frozen_mask_min_s_large_none():
    df = _frozen_df()
    assert not frozen_mask(df, ["a"], min_s=51).any()
    assert not frozen_mask(df, ["a"], min_s=10000).any()


def test_frozen_mask_one_col_changing_breaks():
    df = _frozen_df()
    assert frozen_mask(df, ["a", "b"], min_s=50).sum() == 6
    df["b"] = np.arange(len(df), dtype=float)  # b가 계속 변함 -> 전체가 같지 않음
    assert not frozen_mask(df, ["a", "b"], min_s=10).any()


def test_frozen_mask_gap_breaks_run():
    df = _frozen_df()
    df.loc[7:, "timestamp"] += pd.Timedelta(seconds=1000)  # 행 6 -> 7 간격
    out = frozen_mask(df, ["a"], min_s=50)
    assert not out.any()  # 4~6(20초), 7~9(20초)로 갈라져 모두 50초 미만
    out = frozen_mask(df, ["a"], min_s=20)
    assert list(out) == [False] * 4 + [True] * 6


def test_frozen_mask_empty_and_index_kept():
    df = _frozen_df().iloc[:0]
    assert len(frozen_mask(df, ["a"])) == 0
    df = _frozen_df()
    df.index = list("abcdefghij")
    assert frozen_mask(df, ["a"], min_s=50).index.equals(df.index)


def _cycle_df() -> pd.DataFrame:
    """10초 간격 40행: 주기1(부하 0~5, 무부하 6~8, 정지 9~14, 기타 15~17), 주기2(부하 18~26, 정지 27~30, 무부하 31~34), 끝 부하 35~39."""
    n = 40
    i = np.arange(n)
    comp = np.ones(n, dtype=int)
    comp[0:6] = comp[18:27] = comp[35:40] = 0
    cur = np.full(n, 2.0)  # 기타
    cur[6:9] = cur[31:35] = 4.0  # 무부하
    cur[9:15] = cur[27:31] = 0.2  # 정지
    p = np.full(n, 8.0)
    p[0:6] = 7.0 + 0.1 * i[0:6]
    p[9:15] = 9.0 - 0.1 * i[9:15]  # 분당 -0.6
    p[18:27] = 6.5 + 0.1 * (i[18:27] - 18)
    p[27:31] = 8.0 - 0.05 * i[27:31]  # 분당 -0.3
    p[35:40] = 9.0
    return pd.DataFrame({"timestamp": _ts(n), "COMP": comp, "Motor_current": cur, "TP3": p})


def test_cycle_table_values():
    ct = cycle_table(_cycle_df(), long_load_s=80)
    assert len(ct) == 3
    assert list(ct["완결"]) == [True, True, False]
    assert list(ct["start"]) == [pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=s) for s in (0, 180, 350)]
    assert ct["next_start"].iloc[0] == pd.Timestamp("2020-01-01 00:03:00")
    assert pd.isna(ct["next_start"].iloc[2])
    assert np.allclose(ct["부하_s"], [60, 90, 50])  # 마지막은 다음 행이 없어 끝-시작+중앙값 간격
    assert np.allclose(ct["무부하_s"].iloc[:2], [30, 40])
    assert np.allclose(ct["정지_s"].iloc[:2], [60, 40])
    assert np.allclose(ct["기타_s"].iloc[:2], [30, 0])
    assert np.allclose(ct["비생산_s"].iloc[:2], [120, 80])
    assert np.allclose(ct["TP3_시작"], [7.0, 6.5, 9.0])
    assert np.allclose(ct["TP3_끝"], [7.5, 7.3, 9.0])
    assert np.allclose(ct["TP3_다음시작"].iloc[:2], [6.5, 9.0])
    assert np.allclose(ct["충전속도_bar분"], [0.5, 0.8 / 1.5, 0.0])
    assert np.allclose(ct["정지_하강_bar분"].iloc[:2], [0.6, 0.3])  # 양수 = 하강
    assert np.allclose(ct["비생산_하강_bar분"].iloc[:2], [1.0 / 2, (7.3 - 9.0) / (80 / 60)])
    assert ct.iloc[2][["무부하_s", "정지_s", "기타_s", "비생산_s", "TP3_다음시작", "정지_하강_bar분", "비생산_하강_bar분"]].isna().all()
    assert list(ct["장시간부하"]) == [False, True, False]
    assert list(ct["저압시작"]) == [False, True, False]  # 7.0 < 7.0 은 False


def test_cycle_table_gap_inside_cycle_not_complete():
    df = _cycle_df()
    df.loc[12:, "timestamp"] += pd.Timedelta(seconds=1000)  # 주기1 비부하 구간 안
    ct = cycle_table(df)
    assert list(ct["완결"]) == [False, True, False]
    assert ct.iloc[0][["무부하_s", "정지_s", "기타_s", "비생산_s", "정지_하강_bar분"]].isna().all()
    assert np.isclose(ct["부하_s"].iloc[0], 60)
    assert np.isclose(ct["정지_s"].iloc[1], 40)


def test_cycle_table_gap_after_load_uses_median_step():
    df = _cycle_df()
    df.loc[6:, "timestamp"] += pd.Timedelta(seconds=1000)  # 부하 직후 큰 간격
    ct = cycle_table(df)
    assert np.isclose(ct["부하_s"].iloc[0], 50 + 10)  # 끝-시작 + 중앙값 간격
    assert not ct["완결"].iloc[0]


def test_cycle_table_min_stop_rows():
    ct = cycle_table(_cycle_df(), min_stop_rows=5)
    assert np.isclose(ct["정지_하강_bar분"].iloc[0], 0.6)
    assert pd.isna(ct["정지_하강_bar분"].iloc[1])  # 정지 행 4개


def test_cycle_table_no_load_empty():
    df = _cycle_df()
    df["COMP"] = 1
    ct = cycle_table(df)
    ref = cycle_table(_cycle_df())
    assert len(ct) == 0
    assert list(ct.columns) == list(ref.columns)
    assert len(cycle_table(df.iloc[:0])) == 0


def test_cycle_table_does_not_mutate_input():
    df = _cycle_df()
    before = df.copy()
    cycle_table(df)
    pd.testing.assert_frame_equal(df, before)


def _ct_df() -> pd.DataFrame:
    """cycle_table 형식 합성 표. 1/1: 사용 3개 + 제외 3개(장시간·저압·미완결), 1/2: 사용 2개(min_cycles 미만)."""
    day1, day2 = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")
    rows = [
        # start, 주기(분), 완결, 정지_s, TP3_시작, 충전속도, 정지_하강, 장시간
        (day1 + pd.Timedelta(hours=1), 10, True, 0.0, 8.0, 1.0, 0.1, False),
        (day1 + pd.Timedelta(hours=2), 20, True, 5.0, 8.0, 2.0, 0.3, False),
        (day1 + pd.Timedelta(hours=3), 30, True, 5.0, 8.4, 3.0, np.nan, False),
        (day1 + pd.Timedelta(hours=4), 40, True, 0.0, 8.0, 9.0, 9.0, True),  # 장시간부하
        (day1 + pd.Timedelta(hours=5), 50, True, 0.0, 6.0, 9.0, 9.0, False),  # 저압시작
        (day1 + pd.Timedelta(hours=6), np.nan, False, np.nan, 8.0, 5.0, np.nan, False),  # 미완결
        (day2 + pd.Timedelta(hours=1), 10, True, 0.0, 8.0, 1.0, 0.1, False),
        (day2 + pd.Timedelta(hours=2), 10, True, 0.0, 8.0, 1.0, 0.1, False),
    ]
    st = pd.Series([r[0] for r in rows])
    gap = pd.to_timedelta([r[1] for r in rows], unit="m")
    return pd.DataFrame(
        {
            "start": st,
            "next_start": st + gap,
            "완결": [r[2] for r in rows],
            "정지_s": [r[3] for r in rows],
            "TP3_시작": [r[4] for r in rows],
            "충전속도_bar분": [r[5] for r in rows],
            "정지_하강_bar분": [r[6] for r in rows],
            "장시간부하": [r[7] for r in rows],
            "저압시작": [r[4] < 7.0 for r in rows],
        }
    )


def test_daily_cycle_indicators_values():
    d = daily_cycle_indicators(_ct_df(), min_cycles=3)
    assert d.index.name == "day"
    assert list(d.columns) == ["정지_하강_bar분", "충전속도_bar분", "주기_분", "무정지_비율", "주기수"]
    r = d.loc["2020-01-01"]
    assert r["주기수"] == 3 and d["주기수"].dtype == np.int64
    assert np.isclose(r["정지_하강_bar분"], 0.2)  # 0.1, 0.3 (NaN 제외)
    assert np.isclose(r["충전속도_bar분"], 2.5)  # 1,2,3,5 (미완결 포함, 저압시작·장시간부하 제외)
    assert np.isclose(r["주기_분"], 20.0)
    assert np.isclose(r["무정지_비율"], 1 / 3)


def test_daily_cycle_indicators_min_cycles_nan():
    d = daily_cycle_indicators(_ct_df(), min_cycles=3)
    r = d.loc["2020-01-02"]
    assert r["주기수"] == 2
    assert r[["정지_하강_bar분", "충전속도_bar분", "주기_분", "무정지_비율"]].isna().all()


def test_daily_cycle_indicators_hours_filter():
    d = daily_cycle_indicators(_ct_df(), min_cycles=1, hours=(2, 3))
    assert d.loc["2020-01-01", "주기수"] == 2
    assert np.isclose(d.loc["2020-01-01", "무정지_비율"], 0.0)
    assert d.loc["2020-01-02", "주기수"] == 1


def test_daily_cycle_indicators_does_not_mutate_input():
    ct = _ct_df()
    before = ct.copy()
    daily_cycle_indicators(ct, hours=(0, 23))
    pd.testing.assert_frame_equal(ct, before)
