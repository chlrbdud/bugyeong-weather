"""보정 모델 입력 표 만들기.

한 행 = (지점, 예보 대상 시각, 리드 구간). 열 = 출처별 예보값 + 앙상블 통계 + 대기 구조 변수 + 시간·지점.
학습과 실시간 예측이 같은 함수를 쓰게 해서 두 경로의 입력이 어긋나지 않도록 한다.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from verify.baseline import lead_bucket, load_kma, load_obs, load_openmeteo, regime

SOURCES = ["ECMWF", "GFS", "JMA", "ICON", "KMA"]
OM_MODELS = ["ECMWF", "GFS", "JMA", "ICON"]
STATION_CODE = {"busan": 0, "ulsan": 1, "changwon": 2}

EXTRA_COL = re.compile(
    r"^(cape|total_column_integrated_water_vapour|wind_speed_850hPa|wind_direction_850hPa|"
    r"temperature_850hPa)(?:_previous_day(\d))?_(.+)$")
EXTRA_SHORT = {"cape": "cape", "total_column_integrated_water_vapour": "tcwv",
               "wind_speed_850hPa": "ws850", "wind_direction_850hPa": "wd850",
               "temperature_850hPa": "t850"}
OM_NAME = {"ecmwf_ifs025": "ECMWF", "gfs_seamless": "GFS", "jma_seamless": "JMA",
           "icon_seamless": "ICON"}


# ---------------------------------------------------------------- 대기 구조 변수
def _extra_long(df: pd.DataFrame, from_day: bool) -> pd.DataFrame:
    id_cols = [c for c in ("station", "time", "fetched_kst") if c in df.columns]
    m = df.melt(id_vars=id_cols, var_name="col", value_name="val")
    parts = m["col"].str.extract(EXTRA_COL)
    m = m.assign(var=parts[0].map(EXTRA_SHORT), day=parts[1].fillna("0"),
                 model=parts[2].map(OM_NAME)).dropna(subset=["var", "model"])
    m["val"] = pd.to_numeric(m["val"], errors="coerce")
    m["valid"] = pd.to_datetime(m["time"])
    if from_day:
        m["lead"] = "D" + m["day"]
    else:
        issued = pd.to_datetime(m["fetched_kst"], format="%Y%m%d_%H%M")
        m["lead"] = lead_bucket((m["valid"] - issued).dt.total_seconds() / 3600)
    m = m.dropna(subset=["lead"])
    m["name"] = m["var"] + "_" + m["model"]
    return m[["station", "valid", "lead", "name", "val"]]


def load_extra(data: Path, files: list[Path] | None = None) -> pd.DataFrame:
    """CAPE·가강수량·850hPa 변수. 파일이 없으면 빈 표."""
    parts = []
    if files is None:
        prev = sorted((data / "openmeteo_prev_extra").glob("*/*.csv*"))
        if prev:
            parts.append(_extra_long(pd.concat([pd.read_csv(f) for f in prev]), True).assign(_pri=0))
        snap = sorted((data / "openmeteo_extra").glob("*/*.csv*"))
    else:
        snap = files
    if snap:
        parts.append(_extra_long(pd.concat([pd.read_csv(f) for f in snap]), False).assign(_pri=1))
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts).sort_values("_pri", kind="stable")
    long = long.drop_duplicates(["station", "valid", "lead", "name"], keep="first")
    return long.pivot_table(index=["station", "valid", "lead"], columns="name",
                            values="val", aggfunc="first").reset_index()


# ---------------------------------------------------------------- 특징 만들기
def widen(fc: pd.DataFrame) -> pd.DataFrame:
    """긴 예보 표(source별 행) → 넓은 표(source별 열)."""
    cols = [c for c in ("f_t", "f_p", "f_wd") if c in fc.columns]
    w = fc.pivot_table(index=["station", "valid", "lead"], columns="source", values=cols,
                       aggfunc="last")
    w.columns = [f"{v}_{s}" for v, s in w.columns]
    return w.reset_index()


def add_features(w: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    w = w.copy()
    for s in SOURCES:
        for c in ("f_t", "f_p", "f_wd"):
            if f"{c}_{s}" not in w:
                w[f"{c}_{s}"] = np.nan
        rad = np.deg2rad(w[f"f_wd_{s}"])
        w[f"u_{s}"], w[f"v_{s}"] = -np.sin(rad), -np.cos(rad)  # 바람이 불어가는 방향 성분
    p = w[[f"f_p_{m}" for m in OM_MODELS]]
    t = w[[f"f_t_{m}" for m in OM_MODELS]]
    w["p_mean"], w["p_max"], w["p_std"] = p.mean(axis=1), p.max(axis=1), p.std(axis=1)
    w["p_n1"] = (p >= 1).sum(axis=1)                 # 1mm 이상이라고 본 모델 수
    w["t_mean"], w["t_std"] = t.mean(axis=1), t.std(axis=1)
    # 남풍(부울경 지형성 호우)·동풍 성분: 모델 평균 풍향 기준
    w["v_mean"] = w[[f"v_{m}" for m in OM_MODELS]].mean(axis=1)
    w["u_mean"] = w[[f"u_{m}" for m in OM_MODELS]].mean(axis=1)
    w["hour"] = w["valid"].dt.hour
    doy = w["valid"].dt.dayofyear
    w["doy_s"], w["doy_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    w["stn"] = w["station"].map(STATION_CODE)
    # 앞뒤 시간 강수: 시점 오차를 모델이 스스로 흡수하게 한다
    w = w.sort_values(["station", "lead", "valid"])
    g = w.groupby(["station", "lead"])["p_max"]
    w["p_max_prev"], w["p_max_next"] = g.shift(1), g.shift(-1)
    w["p_mean_3h"] = w.groupby(["station", "lead"])["p_mean"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).sum())
    if extra is not None and not extra.empty:
        w = w.merge(extra, on=["station", "valid", "lead"], how="left")
        for v in ("cape", "tcwv"):
            cols = [c for c in w.columns if c.startswith(f"{v}_")]
            if cols:
                w[f"{v}_max"] = w[cols].max(axis=1)
    return w


def feature_columns(w: pd.DataFrame) -> list[str]:
    skip = {"station", "valid", "lead", "obs_t", "obs_p", "obs_wd", "obs_ws", "regime"}
    return [c for c in w.columns if c not in skip and pd.api.types.is_numeric_dtype(w[c])]


def training_table(data: Path) -> pd.DataFrame:
    fc = pd.concat([load_kma(data), load_openmeteo(data)], ignore_index=True)
    w = add_features(widen(fc), load_extra(data))
    obs = load_obs(data)
    m = w.merge(obs, on=["station", "valid"], how="inner")
    m["regime"] = regime(m["obs_wd"], m["obs_ws"])
    return m.sort_values("valid").reset_index(drop=True)
