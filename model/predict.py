"""가장 최근 수집분으로 향후 48시간 보정 예보를 낸다.

입력: 최신 Open-Meteo 스냅샷 + 최신 대기 구조 변수 스냅샷 + 최신 기상청 단기예보 파일.
출력: forecasts/latest.csv, forecasts/latest.md

학습된 모델(models/D0~D2.joblib)이 없으면 아무것도 하지 않고 끝난다.
"""
import argparse
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model.features import add_features, load_extra, widen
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


def predict(w: pd.DataFrame, models: Path) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).floor("h")
    w = w[(w["valid"] > now) & (w["valid"] <= now + pd.Timedelta(hours=48))]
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
        r["KMA_강수"], r["ECMWF_강수"] = g["f_p_KMA"].values, g["f_p_ECMWF"].values
        out.append(r)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out)
    # 같은 시각이 두 리드에 걸치면 짧은 리드를 쓴다
    return df.sort_values("lead").drop_duplicates(["station", "valid"]).sort_values(["station", "valid"])


def render(df: pd.DataFrame) -> str:
    lines = [f"# 부울경 보정 예보 ({datetime.now():%Y-%m-%d %H:%M} 생성)\n\n",
             "확률은 시간당 강수량 기준. ⚠ = 검증 구간에서 CSI가 가장 높았던 문턱을 넘은 시간. "
             "q90은 '많이 오면 이 정도'.\n"]
    for st, g in df.groupby("station"):
        lines.append(f"\n## {KOR.get(st, st)}\n\n| 시각 | 기온 | P(≥1mm) | P(≥10mm) | 강수 중앙/q90 | 기상청 | ECMWF |\n"
                     "|---|---|---|---|---|---|---|\n")
        for _, r in g.iterrows():
            p1 = f"{r.get('P1', np.nan):.0%}" if pd.notna(r.get("P1")) else "-"
            p10 = f"{r.get('P10', np.nan):.0%}" if pd.notna(r.get("P10")) else "-"
            if r.get("P10_경보") is True:
                p10 += " ⚠"
            kma = "-" if pd.isna(r["KMA_강수"]) else f"{r['KMA_강수']:.1f}"
            ec = "-" if pd.isna(r["ECMWF_강수"]) else f"{r['ECMWF_강수']:.1f}"
            lines.append(f"| {r['valid']:%m-%d %H시} | {r['기온']:.1f} | {p1} | {p10} | "
                         f"{r['강수_중앙']:.1f}/{r['강수_q90']:.1f} | {kma} | {ec} |\n")
    return "".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "forecasts")
    a = ap.parse_args(argv)
    if not list(a.models.glob("D*.joblib")):
        print("학습된 모델 없음 — 예측 건너뜀")
        return
    w = current_table(a.data)
    df = predict(w, a.models) if not w.empty else pd.DataFrame()
    if df.empty:
        print("예측할 시간대 없음")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "latest.csv", index=False, float_format="%.3f")
    (a.out / "latest.md").write_text(render(df), encoding="utf-8")
    print(f"{len(df)}행 → {a.out / 'latest.md'}")


if __name__ == "__main__":
    main()
