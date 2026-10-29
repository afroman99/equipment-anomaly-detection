"""누설 상태 지수: 기준 구간 대비 방향 보정 마할라노비스 거리."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import MinCovDet


# 이름 뜻: fit(맞추다) + baseline(기준) → 기준 구간 행으로 평균 벡터와 공분산 행렬을 구한다
def fit_baseline(
    daily: pd.DataFrame,
    cols: list[str],
    base_mask: pd.Series,
    robust: bool = False,
    random_state: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """base_mask가 True이고 cols가 모두 NaN이 아닌 행으로 (μ, Σ)를 구한다.

    μ는 cols를 index로 하는 Series, Σ는 cols x cols DataFrame. daily는 바꾸지 않는다.
    robust=False: 표본 평균과 np.cov(ddof=1). robust=True: sklearn MinCovDet(random_state)의
    location_/covariance_. 기준 행이 cols 개수 + 1개 미만이면 ValueError.
    """
    x = daily.loc[np.asarray(base_mask, dtype=bool), cols].dropna()
    if len(x) < len(cols) + 1:
        raise ValueError(f"기준 행이 부족하다: {len(x)}행 (필요 {len(cols) + 1}행 이상)")
    v = x.to_numpy(dtype=float)
    if robust:
        mcd = MinCovDet(random_state=random_state).fit(v)
        mu, cov = mcd.location_, mcd.covariance_
    else:
        mu, cov = v.mean(axis=0), np.cov(v, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    return pd.Series(mu, index=cols), pd.DataFrame(cov, index=cols, columns=cols)


# 이름 뜻: leak(누설) + index(지수) → 기준 구간 대비 방향 보정 마할라노비스 거리와 기여도를 계산한다
def leak_index(
    daily: pd.DataFrame,
    cols: list[str],
    base_mask: pd.Series,
    worse: dict[str, int],
    robust: bool = False,
    random_state: int = 0,
) -> pd.DataFrame:
    """일별 지표 daily의 cols를 기준 구간(base_mask) 대비 누설 상태 지수로 바꾼다. daily는 바꾸지 않는다.

    worse[col] = +1(클수록 나쁨) / -1(작을수록 나쁨). cols에 없는 키가 있으면 KeyError(col 이름 포함).
    (μ, Σ)는 fit_baseline으로 구한다. 역행렬은 np.linalg.pinv(유사역행렬)를 써서
    Σ가 특이(예: 기준 구간에서 한 지표가 상수)해도 계산이 깨지지 않는다.
    d = x - μ, 방향 보정 e = d * 부호(양수 = 나쁜 쪽). 출력 컬럼(순서 고정):
    - D2 = dᵀ Σ⁻¹ d (양쪽 방향 마할라노비스 거리 제곱)
    - D2_나쁜쪽 = d_wᵀ Σ⁻¹ d_w. d_w는 e_i <= 0(좋은 쪽) 성분을 0으로 만든 d (나쁜 쪽 이탈만 반영)
    - 방향점수 = e_i / sqrt(Σ_ii)의 지표 평균 (양수 = 평균적으로 나쁜 쪽)
    - p_나쁜쪽 = D2_나쁜쪽의 카이제곱 생존함수(df = len(cols)). 근사 참고값일 뿐 검정 p값으로 쓰지 않는다.
      (일별 값의 자기상관, 비정규성, 한쪽 절단 때문에 분포 가정이 맞지 않는다)
    - 기여_{col} = d_w,i * (Σ⁻¹ d_w)_i. 합이 D2_나쁜쪽과 같고, 지표 간 상관 때문에 개별 값은 음수일 수 있다.
    cols에 NaN이 있는 행은 모든 출력이 NaN. 출력 index는 daily.index.
    """
    for c in cols:
        if c not in worse:
            raise KeyError(f"worse에 {c!r} 방향이 없다")
    mu, cov = fit_baseline(daily, cols, base_mask, robust, random_state)
    prec = np.linalg.pinv(cov.to_numpy())  # 유사역행렬
    sign = np.array([worse[c] for c in cols], dtype=float)
    sd = np.sqrt(np.diag(cov.to_numpy()))

    x = daily[cols].to_numpy(dtype=float)
    ok = ~np.isnan(x).any(axis=1)
    d = np.where(ok[:, None], x - mu.to_numpy(), 0.0)  # NaN 행은 0으로 두고 마지막에 NaN 처리
    e = d * sign
    d_w = np.where(e > 0, d, 0.0)
    pd_w = d_w @ prec  # (Σ⁻¹ d_w)ᵀ, Σ는 대칭
    contrib = d_w * pd_w
    d2 = np.einsum("ij,jk,ik->i", d, prec, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (e / sd).mean(axis=1)  # sd가 0인 지표는 inf/NaN이 된다
    d2_w = contrib.sum(axis=1)

    out = pd.DataFrame(
        {
            "D2": d2,
            "D2_나쁜쪽": d2_w,
            "방향점수": score,
            "p_나쁜쪽": chi2.sf(d2_w, df=len(cols)),
            **{f"기여_{c}": contrib[:, i] for i, c in enumerate(cols)},
        },
        index=daily.index,
    )
    out[~ok] = np.nan
    return out
