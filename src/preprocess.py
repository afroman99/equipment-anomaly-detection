"""MetroPT-3 데이터 로딩·정제 함수."""

from pathlib import Path

import pandas as pd

from src.signals import absorb_short_runs, frozen_mask

ANALOG_COLS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]
DIGITAL_COLS = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]

# 운영사 고장 보고서(공기 누설 4건). 평가에만 쓰고 지표 정의·임계값에는 쓰지 않는다.
FAILURES = pd.DataFrame(
    {
        "start": pd.to_datetime(
            [
                "2020-04-18 00:00",
                "2020-05-29 23:30",
                "2020-06-05 10:00",
                "2020-07-15 14:30",
            ]
        ),
        "end": pd.to_datetime(
            [
                "2020-04-18 23:59",
                "2020-05-30 06:00",
                "2020-06-07 14:30",
                "2020-07-15 19:00",
            ]
        ),
        # 2번 정비일은 원문이 "30Apr 12:00"이다. 이 분석은 5/30 12:00으로 가정한다. 1번은 정비 기록 없음.
        "maintenance": pd.to_datetime(
            [None, "2020-05-30 12:00", "2020-06-08 16:00", "2020-07-16 00:00"]
        ),
    },
    index=pd.Index([1, 2, 3, 4], name="failure_id"),
)


# 이름 뜻: load(불러오기) + metropt3(데이터셋 이름) → 원본 CSV를 읽어 분석용 형태로 만든다
def load_metropt3(path: str | Path) -> pd.DataFrame:
    """원본 CSV를 읽어 timestamp 파싱, 이름 없는 인덱스 열 제거, 디지털 신호를 int8로 바꿔 반환."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.drop(columns=["Unnamed: 0"])
    df[DIGITAL_COLS] = df[DIGITAL_COLS].astype("int8")
    return df


# 이름 뜻: clean(정제하다) + metropt3(데이터셋 이름) → 측정 결함(기록 정지, COMP 깜빡임)만 걸러낸다
def clean_metropt3(
    df: pd.DataFrame,
    analog_cols: list[str] = ANALOG_COLS,
    comp_col: str = "COMP",
    time_col: str = "timestamp",
    min_rows: int = 2,
    frozen_min_s: float = 600,
    max_gap_s: float = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """측정 결함만 제거한 (정제 df, 보고표)를 반환. 실제 운전 구간은 지우지 않는다.

    순서: 시간순 안정 정렬 -> 기록 정지 행 제외(아날로그 전부 frozen_min_s초 이상 불변)
    -> 남은 행에서 min_rows행 미만 COMP 깜빡임을 앞 구간 값으로 보정(max_gap_s초 넘는 간격 너머로는 채우지 않음).
    보고표는 index "항목"(원본·기록 정지 제외·COMP 채터링 보정·결과), 컬럼 "행 수"·"비율"(원본 행 수 대비).
    입력 df는 바꾸지 않고 정제 df의 index는 0부터 다시 매긴다.
    """
    n0 = len(df)
    df = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    frozen = frozen_mask(df, analog_cols, frozen_min_s, time_col, max_gap_s)
    df = df[~frozen].reset_index(drop=True)
    comp = absorb_short_runs(df[time_col], df[comp_col], min_rows, max_gap_s)
    n_fixed = int((comp != df[comp_col]).sum())
    df = df.assign(**{comp_col: comp})
    counts = [n0, int(frozen.sum()), n_fixed, len(df)]
    report = pd.DataFrame(
        {"행 수": counts, "비율": [c / n0 if n0 else float("nan") for c in counts]},
        index=pd.Index(
            ["원본", "기록 정지 제외", "COMP 채터링 보정", "결과"], name="항목"
        ),
    )
    return df, report


# 이름 뜻: find(찾기) + gaps(공백) → 기록이 끊긴 시간 공백을 찾는다
def find_gaps(ts: pd.Series, min_gap_s: float = 60) -> pd.DataFrame:
    """연속된 두 기록 사이 간격이 min_gap_s초를 넘는 구간(결측 구간)을 시작·끝·길이(시간)로 반환."""
    ts = ts.sort_values().reset_index(drop=True)
    dt = ts.diff().dt.total_seconds()
    mask = dt > min_gap_s
    return pd.DataFrame(
        {
            "start": ts.shift()[mask].values,
            "end": ts[mask].values,
            "gap_h": dt[mask].values / 3600,
        }
    )


# 이름 뜻: gaps(공백) + in_window(창 안의) → 지정한 기간과 겹치는 시간 공백만 고른다
def gaps_in_window(
    gaps: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DataFrame:
    """find_gaps 결과 중 [start, end] 구간과 겹치는 결측 구간만 반환."""
    return gaps[
        (gaps["end"] >= pd.Timestamp(start)) & (gaps["start"] <= pd.Timestamp(end))
    ]
