"""가장 최근 수집분으로 향후 48시간 보정 예보를 낸다.

입력: 최신 Open-Meteo 스냅샷 + 최신 대기 구조 변수 스냅샷 + 최신 기상청 단기예보 파일.
출력: forecasts/latest.csv, forecasts/latest.md

학습된 모델(models/D0~D2.joblib)이 없으면 '보정 전 앙상블'로 낸다:
  기온 = 출처 평균, P(≥x) = x 이상을 낸 출처 비율, 강수 중앙 = 출처 중앙값, q90 = 출처 최댓값.
어느 쪽이든 마지막에 최근 6시간 AWS 기온 관측과의 오차로 앞쪽 12시간 기온을 바로잡는다.
"""
import argparse
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model import nowcast
from model.features import SOURCES, add_features, load_extra, widen
from verify.baseline import _om_long, load_kma_raw

ROOT = Path(__file__).resolve().parent.parent
KOR = {"busan": "부산", "ulsan": "울산", "changwon": "창원"}


def latest(folder: Path) -> list[Path]:
    files = sorted(folder.glob("*/*.csv*"), key=lambda p: p.name)
    return files[-1:] if files else []


def current_table(data: Path) -> pd.DataFrame:
    parts = []
    om = latest(data / "openmeteo_snapshot")
    if om:
        parts.append(_om_long(pd.read_csv(om[0]), False))
    kma = latest(data / "kma_forecast")
    if kma:
        k = load_kma_raw(data, kma)
        if not k.empty:
            parts.append(k.drop(columns=["issued", "lead_h"]))
    if not parts:
        return pd.DataFrame()
    fc = pd.concat(parts, ignore_index=True)
    extra_files = latest(data / "openmeteo_extra")
    extra = load_extra(data, extra_files) if extra_files else None
    return add_features(widen(fc), extra)


ASOS_TO_AWS = {"busan": 159, "ulsan": 152, "changwon": 155}


def now_kst() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).floor("h")


def window(w: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """최근 6시간(기온 바로잡기용)부터 48시간 뒤까지."""
    return w[(w["valid"] > now - pd.Timedelta(hours=6)) & (w["valid"] <= now + pd.Timedelta(hours=48))]


def _raw_cols(r: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    for s in SOURCES:
        r[f"{s}_강수"] = g[f"f_p_{s}"].values
        r[f"{s}_기온"] = g[f"f_t_{s}"].values
    return r


def baseline(w: pd.DataFrame) -> pd.DataFrame:
    g = w.sort_values("lead").drop_duplicates(["station", "valid"])
    p = g[[f"f_p_{s}" for s in SOURCES]]
    t = g[[f"f_t_{s}" for s in SOURCES]]
    n = p.notna().sum(axis=1).replace(0, np.nan)
    r = g[["station", "valid", "lead"]].copy()
    r["기온"] = t.mean(axis=1).values
    r["P1"] = ((p >= 1).sum(axis=1) / n).values
    r["P10"] = ((p >= 10).sum(axis=1) / n).values
    r["P30"] = ((p >= 30).sum(axis=1) / n).values
    r["P10_경보"] = r["P10"] >= 0.5
    r["강수_중앙"] = p.median(axis=1).fillna(0).values
    r["강수_q90"] = p.max(axis=1).fillna(0).values
    r["모드"] = "앙상블(보정 전)"
    return _raw_cols(r, g).sort_values(["station", "valid"])


def nowcast_temp(df: pd.DataFrame, data: Path, now: pd.Timestamp, hours: int = 12) -> pd.DataFrame:
    """최근 6시간 '관측 - 예보' 평균을 앞쪽 시간에 지수적으로 줄여가며 더한다 (e-folding 6시간)."""
    df = df.copy()
    df["기온_관측보정"] = 0.0
    files = sorted((data / "aws").glob("*.csv*"))[-2:]
    if not files:
        return df
    aws = pd.concat([pd.read_csv(f) for f in files])
    if "TA" not in aws.columns:
        return df
    aws["valid"] = pd.to_datetime(aws["tm"])
    for st, stn in ASOS_TO_AWS.items():
        o = aws[aws["STN"] == stn].set_index("valid")["TA"]
        m = (df["station"] == st) & (df["valid"] <= now)
        past = df[m].set_index("valid")["기온"]
        err = (o.reindex(past.index) - past).dropna()
        if len(err) < 3:
            continue
        bias = float(err.mean())
        fut = (df["station"] == st) & (df["valid"] > now) & (df["valid"] <= now + pd.Timedelta(hours=hours))
        h = (df.loc[fut, "valid"] - now).dt.total_seconds() / 3600
        adj = bias * np.exp(-h / 6.0)
        df.loc[fut, "기온"] += adj
        df.loc[fut, "기온_관측보정"] = adj
    return df


def predict(w: pd.DataFrame, models: Path) -> pd.DataFrame:
    out = []
    for lead, g in w.groupby("lead"):
        f = models / f"{lead}.joblib"
        if not f.exists() or g.empty:
            continue
        b = joblib.load(f)
        X = g.reindex(columns=b["features"])
        r = g[["station", "valid", "lead"]].copy()
        r["기온"] = b["temp"].predict(X)
        for thr, key in [(1.0, "P1"), (10.0, "P10"), (30.0, "P30")]:
            if thr in b["prob"]:
                r[key] = b["prob"][thr]["model"].predict_proba(X)[:, 1]
                r[f"{key}_경보"] = r[key] >= b["prob"][thr]["cut"]
        r["강수_중앙"] = np.clip(b["q"][0.5].predict(X), 0, None)
        r["강수_q90"] = np.clip(b["q"][0.9].predict(X), 0, None)
        r["모드"] = "보정모델"
        out.append(_raw_cols(r, g))
    if not out:
        return pd.DataFrame()
    df = pd.concat(out)
    # 같은 시각이 두 리드에 걸치면 짧은 리드를 쓴다
    return df.sort_values("lead").drop_duplicates(["station", "valid"]).sort_values(["station", "valid"])


def add_tide(df: pd.DataFrame, data: Path) -> pd.DataFrame:
    """만조 앞뒤 2시간 안에 많은 비(P≥10mm 경보, 또는 비 올 확률 50% 이상이면서 q90 ≥ 10mm)가 겹치면 표시."""
    files = sorted((data / "tide").glob("*.csv"))
    df = df.copy()
    df["만조겹침"] = False
    if not files:
        return df
    t = pd.concat([pd.read_csv(f) for f in files])
    t = t[t["kind"] == "high"]
    t["tm"] = pd.to_datetime(t["tm"])
    alert = df["P10_경보"] if "P10_경보" in df else pd.Series(False, index=df.index)
    p1 = df["P1"] if "P1" in df else pd.Series(0.0, index=df.index)
    heavy = alert.fillna(False).astype(bool) | ((df["강수_q90"] >= 10) & (p1.fillna(0) >= 0.5))
    for i in df.index[heavy]:
        hi = t.loc[t["station"] == df.at[i, "station"], "tm"]
        if ((hi - df.at[i, "valid"]).abs() <= pd.Timedelta(hours=2)).any():
            df.at[i, "만조겹침"] = True
    return df


def render(df: pd.DataFrame) -> str:
    mode = df["모드"].iloc[0] if "모드" in df else "보정모델"
    lines = [f"# 부울경 예보 — {mode} ({datetime.now():%Y-%m-%d %H:%M} 생성)\n\n",
             "확률은 시간당 강수량 기준. ⚠ = 검증 구간에서 CSI가 가장 높았던 문턱을 넘은 시간. "
             "q90은 '많이 오면 이 정도'. 🌊만조 = 많은 비와 만조가 2시간 안에 겹침(해안 침수 주의).\n"]
    for st, g in df.groupby("station"):
        lines.append(f"\n## {KOR.get(st, st)}\n\n| 시각 | 기온 | P(≥1mm) | P(≥10mm) | 강수 중앙/q90 | 기상청 | ECMWF |\n"
                     "|---|---|---|---|---|---|---|\n")
        for _, r in g.iterrows():
            p1 = f"{r.get('P1', np.nan):.0%}" if pd.notna(r.get("P1")) else "-"
            p10 = f"{r.get('P10', np.nan):.0%}" if pd.notna(r.get("P10")) else "-"
            if r.get("P10_경보") == True:  # noqa: E712 (numpy bool)
                p10 += " ⚠"
            kma = "-" if pd.isna(r.get("KMA_강수")) else f"{r['KMA_강수']:.1f}"
            ec = "-" if pd.isna(r.get("ECMWF_강수")) else f"{r['ECMWF_강수']:.1f}"
            if r.get("만조겹침") == True:  # noqa: E712
                p10 += " 🌊만조"
            lines.append(f"| {r['valid']:%m-%d %H시} | {r['기온']:.1f} | {p1} | {p10} | "
                         f"{r['강수_중앙']:.1f}/{r['강수_q90']:.1f} | {kma} | {ec} |\n")
    return "".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "forecasts")
    ap.add_argument("--now", help="기준 시각 (테스트용, 'YYYY-MM-DD HH:00')")
    a = ap.parse_args(argv)
    clock = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    now = clock.floor("h")
    w = current_table(a.data)
    if w.empty:
        print("예보 자료 없음")
        return
    w = window(w, now)
    has_model = bool(list(a.models.glob("D*.joblib")))
    df = predict(w, a.models) if has_model else pd.DataFrame()
    if df.empty:
        print("학습된 모델 없음 → 앙상블로 냄" if not has_model else "모델 예측 실패 → 앙상블로 냄")
        df = baseline(w)
    if df.empty:
        print("예측할 시간대 없음")
        return
    df = nowcast_temp(df, a.data, now)
    df = nowcast.apply_all(df, a.data, clock, ROOT)
    df = df[df["valid"] > now]
    df = add_tide(df, a.data)
    df.attrs["now"] = now
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "latest.csv", index=False, float_format="%.3f")
    (a.out / "latest.md").write_text(render(df), encoding="utf-8")
    print(f"{len(df)}행 → {a.out / 'latest.md'}")


if __name__ == "__main__":
    main()
