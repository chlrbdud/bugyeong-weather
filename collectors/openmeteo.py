"""Open-Meteo를 통한 해외 모델 예보(ECMWF, GFS, JMA, ICON) 저장. 키 불필요(비상업 무료).

두 가지 모드:
    python -m collectors.openmeteo snapshot              # 지금 발표된 예보 전체를 발표시각과 함께 저장 (매일)
    python -m collectors.openmeteo backfill 2024-01-01 2026-12-10
        # Previous Runs API: 1일 전·2일 전에 나온 예보를 시각별로 복원 (학습용 과거 자료)
"""
import sys
from datetime import date, datetime, timedelta

import pandas as pd

from collectors.common import DATA, STATIONS, get_json, now_kst

MODELS = ["ecmwf_ifs025", "gfs_seamless", "jma_seamless", "icon_seamless"]
VARS = ["temperature_2m", "precipitation", "relative_humidity_2m",
        "wind_speed_10m", "wind_direction_10m", "pressure_msl", "cloud_cover"]

# 3단계용 대기 구조 변수. 850hPa 바람은 Previous Runs에 과거분이 없어서 지금부터 스냅샷으로만 쌓는다.
EXTRA_SNAP = ["cape", "total_column_integrated_water_vapour",
              "wind_speed_850hPa", "wind_direction_850hPa", "temperature_850hPa"]
EXTRA_PREV = ["cape", "total_column_integrated_water_vapour"]

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def to_frame(js: dict) -> pd.DataFrame:
    # 여러 모델을 한 번에 요청하면 열 이름이 '변수_모델' 형태로 온다.
    return pd.DataFrame(js["hourly"])


def snapshot():
    issued = now_kst().strftime("%Y%m%d_%H%M")
    frames = []
    for key, st in STATIONS.items():
        js = get_json(FORECAST_URL, {
            "latitude": st["lat"], "longitude": st["lon"], "hourly": ",".join(VARS),
            "models": ",".join(MODELS), "forecast_days": 4, "timezone": "Asia/Seoul",
        })
        df = to_frame(js)
        df.insert(0, "station", key)
        df.insert(1, "fetched_kst", issued)
        frames.append(df)
        print(f"[OM] snapshot {st['name']} rows={len(df)}")
    out = DATA / "openmeteo_snapshot" / issued[:4] / f"{issued}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out, index=False)
    print(f"saved {out}")
    snapshot_extra(issued)


def snapshot_extra(issued: str):
    """대기 구조 변수는 모델마다 제공 여부가 달라서 모델별로 따로 요청하고, 실패해도 본 수집을 막지 않는다."""
    frames = []
    for key, st in STATIONS.items():
        for model in MODELS:
            try:
                js = get_json(FORECAST_URL, {
                    "latitude": st["lat"], "longitude": st["lon"], "hourly": ",".join(EXTRA_SNAP),
                    "models": model, "forecast_days": 4, "timezone": "Asia/Seoul",
                }, retries=2)
            except RuntimeError as e:
                print(f"[OM] extra {st['name']} {model} 실패: {e}")
                continue
            df = to_frame(js).rename(columns=lambda c: c if c == "time" else f"{c}_{model}")
            df.insert(0, "station", key)
            df.insert(1, "fetched_kst", issued)
            frames.append(df.set_index(["station", "fetched_kst", "time"]))
    if not frames:
        return
    wide = pd.concat(frames, axis=1)
    wide = wide.T.groupby(level=0).first().T.reset_index()  # 지점별로 나뉜 같은 열 합치기
    out = DATA / "openmeteo_extra" / issued[:4] / f"{issued}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out, index=False)
    print(f"saved {out} cols={wide.shape[1]}")


def backfill_extra(start: str, end: str):
    """CAPE·가강수량 과거 예보(1·2일 전). 본 백필과 같은 방식, 저장 위치만 다르다."""
    hourly = EXTRA_PREV + [f"{v}_previous_day{d}" for v in EXTRA_PREV for d in (1, 2)]
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    for key, st in STATIONS.items():
        cur = s
        while cur <= e:
            chunk_end = min(e, cur + timedelta(days=89))
            js = get_json(PREV_URL, {
                "latitude": st["lat"], "longitude": st["lon"], "hourly": ",".join(hourly),
                "models": ",".join(MODELS), "start_date": cur.isoformat(),
                "end_date": chunk_end.isoformat(), "timezone": "Asia/Seoul",
            }, timeout=120)
            df = to_frame(js)
            df.insert(0, "station", key)
            out = DATA / "openmeteo_prev_extra" / key / f"{cur:%Y%m%d}_{chunk_end:%Y%m%d}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            print(f"[OM] backfill-extra {st['name']} {cur}~{chunk_end} rows={len(df)}")
            cur = chunk_end + timedelta(days=1)


def backfill(start: str, end: str):
    hourly = VARS + [f"{v}_previous_day{d}" for v in VARS for d in (1, 2)]
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    for key, st in STATIONS.items():
        cur = s
        while cur <= e:
            chunk_end = min(e, cur + timedelta(days=89))  # 요청당 90일
            js = get_json(PREV_URL, {
                "latitude": st["lat"], "longitude": st["lon"], "hourly": ",".join(hourly),
                "models": ",".join(MODELS), "start_date": cur.isoformat(),
                "end_date": chunk_end.isoformat(), "timezone": "Asia/Seoul",
            }, timeout=120)
            df = to_frame(js)
            df.insert(0, "station", key)
            out = DATA / "openmeteo_prev" / key / f"{cur:%Y%m%d}_{chunk_end:%Y%m%d}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            print(f"[OM] backfill {st['name']} {cur}~{chunk_end} rows={len(df)}")
            cur = chunk_end + timedelta(days=1)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    if mode == "snapshot":
        snapshot()
    elif mode == "backfill":
        backfill(sys.argv[2], sys.argv[3])
    elif mode == "backfill-extra":
        backfill_extra(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("mode: snapshot | backfill START END | backfill-extra START END")
