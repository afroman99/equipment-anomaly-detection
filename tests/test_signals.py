"""src/signals.py 검증 (작은 합성 데이터)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.signals import (
    STATE_ORDER,
    align_to_events,
    daily_leak_indicators,
    daily_ops,
    drop_rate,
    find_runs,
    flag_out_of_range,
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
