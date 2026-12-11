"""기준 검증: 기상청·해외 모델 예보를 ASOS 관측과 맞대어 본다.

기상청 오보 분석에서 나온 약점을 그대로 검증 항목으로 삼는다.
  1. 정확도(ACC) 함정  → 비 온 경우만 따지는 CSI·POD·FAR를 주 지표로 쓰고, ACC는 비교용으로만 낸다.
  2. 극한 과소예측      → 시간당 10·30mm, 6시간 30·50mm 임계값과 상위 사례의 예보/관측 비율을 따로 본다.
  3. 위치·시점 오차      → 앞뒤 1시간을 허용한 CSI를 같이 내서, 비는 맞혔는데 시점만 어긋난 경우를 구분한다.
  4. 지형·바람 방향      → 관측 풍향으로 남풍계·동풍계·기타를 나눠 따로 집계한다 (부울경 지형성 호우).
  5. 표본 부족           → 사례 20건 미만인 칸은 '표본 부족'으로 표시한다.

사용법:
    python -m verify.baseline                      # data/ 전체
    python -m verify.baseline --since 2024-01-01   # 기간 지정
    python -m verify.baseline --data /경로/data --out reports
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

HOURLY_THR = [0.1, 1.0, 5.0, 10.0, 30.0]   # mm/h
SIXH_THR = [10.0, 30.0, 50.0]              # mm/6h
MIN_EVENTS = 20
LEADS = ["D0", "D1", "D2"]


# ---------------------------------------------------------------- 불러오기
def load_obs(data: Path) -> pd.DataFrame:
    files = sorted((data / "asos").glob("*/*.csv"))
    if not files:
        raise SystemExit("ASOS 관측 파일이 없음")
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files])
    out = pd.DataFrame({
        "station": df["station"],
        "valid": pd.to_datetime(df["tm"]),
        "obs_t": pd.to_numeric(df.get("ta"), errors="coerce"),
        # ASOS rn은 비가 없으면 빈칸이다. 빈칸을 0으로 본다 (결측과 무강수가 구분되지 않는 한계).
        "obs_p": pd.to_numeric(df.get("rn"), errors="coerce").fillna(0.0),
        "obs_wd": pd.to_numeric(df.get("wd"), errors="coerce"),
        "obs_ws": pd.to_numeric(df.get("ws"), errors="coerce"),
    })
    return out.drop_duplicates(["station", "valid"], keep="last")


def parse_kma_pcp(v) -> float:
    """기상청 PCP 문자열 → mm. 범주형이라 구간 중앙값을 쓴다."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    if s in ("강수없음", "0", "-"):
        return 0.0
    if "미만" in s:
        return 0.5
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    if "이상" in s:
        return nums[0]          # '50.0mm 이상' → 50 (상한이 잘린 값)
    return sum(nums) / len(nums)


def lead_bucket(hours: pd.Series) -> pd.Series:
    b = pd.Series(pd.NA, index=hours.index, dtype="object")
    for i, name in enumerate(LEADS):
        b[(hours >= 24 * i) & (hours < 24 * (i + 1))] = name
    return b


def load_kma_raw(data: Path, files: list[Path] | None = None) -> pd.DataFrame:
    """모든 발표분을 그대로 (발표 시각 포함). 예보 수정 속도 분석에 쓴다."""
    if files is None:
        files = sorted((data / "kma_forecast").glob("*/*.csv*"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files])
    df = df[df["category"].isin(["TMP", "PCP", "VEC", "WSD"])]
    df["issued"] = pd.to_datetime(df["baseDate"] + df["baseTime"].str.zfill(4), format="%Y%m%d%H%M")
    df["valid"] = pd.to_datetime(df["fcstDate"] + df["fcstTime"].str.zfill(4), format="%Y%m%d%H%M")
    wide = df.pivot_table(index=["station", "issued", "valid"], columns="category",
                          values="fcstValue", aggfunc="first").reset_index()
    out = pd.DataFrame({
        "station": wide["station"], "issued": wide["issued"], "valid": wide["valid"],
        "f_t": pd.to_numeric(wide["TMP"], errors="coerce") if "TMP" in wide else np.nan,
        "f_p": wide["PCP"].map(parse_kma_pcp) if "PCP" in wide else np.nan,
        "f_wd": pd.to_numeric(wide["VEC"], errors="coerce") if "VEC" in wide else np.nan,
        "source": "KMA",
    })
    out["lead_h"] = (out["valid"] - out["issued"]).dt.total_seconds() / 3600
    out["lead"] = lead_bucket(out["lead_h"])
    return out.dropna(subset=["lead"])


def load_kma(data: Path) -> pd.DataFrame:
    out = load_kma_raw(data)
    if out.empty:
        return out
    # 같은 리드 구간 안에서는 가장 최근 발표분 하나만 쓴다.
    out = out.sort_values("issued").drop_duplicates(["source", "station", "valid", "lead"], keep="last")
    return out.drop(columns=["issued", "lead_h"])


OM_COL = re.compile(
    r"^(temperature_2m|precipitation|wind_direction_10m)(?:_previous_day(\d))?_(.+)$")
OM_NAME = {"ecmwf_ifs025": "ECMWF", "gfs_seamless": "GFS", "jma_seamless": "JMA",
           "icon_seamless": "ICON"}
OM_VAR = {"temperature_2m": "f_t", "precipitation": "f_p", "wind_direction_10m": "f_wd"}


def _om_long(df: pd.DataFrame, lead_from_day: bool) -> pd.DataFrame:
    id_cols = [c for c in ("station", "time", "fetched_kst") if c in df.columns]
    m = df.melt(id_vars=id_cols, var_name="col", value_name="val")
    parts = m["col"].str.extract(OM_COL)
    m = m.assign(var=parts[0].map(OM_VAR), day=parts[1].fillna("0"), model=parts[2].map(OM_NAME))
    m = m.dropna(subset=["var", "model"])
    m["val"] = pd.to_numeric(m["val"], errors="coerce")
    m["valid"] = pd.to_datetime(m["time"])
    if lead_from_day:
        m["lead"] = "D" + m["day"]
    else:
        issued = pd.to_datetime(m["fetched_kst"], format="%Y%m%d_%H%M")
        m["lead"] = lead_bucket((m["valid"] - issued).dt.total_seconds() / 3600)
        m = m[m["day"] == "0"]
    m = m.dropna(subset=["lead"])
    wide = m.pivot_table(index=["station", "valid", "lead", "model"], columns="var",
                         values="val", aggfunc="last").reset_index()
    return wide.rename(columns={"model": "source"})


def load_openmeteo(data: Path) -> pd.DataFrame:
    frames = []
    prev = sorted((data / "openmeteo_prev").glob("*/*.csv*"))
    if prev:
        frames.append(_om_long(pd.concat([pd.read_csv(f) for f in prev]), True).assign(_pri=0))
    snaps = sorted((data / "openmeteo_snapshot").glob("*/*.csv*"))
    if snaps:
        # 스냅샷은 발표 순서대로 쌓이므로 마지막 것이 가장 짧은 리드다.
        s = _om_long(pd.concat([pd.read_csv(f) for f in snaps]), False).assign(_pri=1)
        frames.append(s)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_values("_pri", kind="stable")
    # 과거 복원(prev)과 스냅샷이 겹치면 prev를 쓴다.
    return df.drop_duplicates(["source", "station", "valid", "lead"], keep="first").drop(columns="_pri")


# ---------------------------------------------------------------- 지표
def regime(wd: pd.Series, ws: pd.Series) -> pd.Series:
    r = pd.Series("기타(북·서풍)", index=wd.index)
    r[(wd >= 135) & (wd < 225)] = "남풍계"
    r[(wd >= 45) & (wd < 135)] = "동풍계"
    r[(ws < 1.0) | wd.isna()] = "무풍·결측"
    return r


def contingency(f: pd.Series, o: pd.Series, thr: float) -> dict:
    fy, oy = f >= thr, o >= thr
    hit, miss, fa = int((fy & oy).sum()), int((~fy & oy).sum()), int((fy & ~oy).sum())
    cn = int((~fy & ~oy).sum())
    n = hit + miss + fa + cn
    return {
        "events": hit + miss, "hit": hit, "miss": miss, "fa": fa,
        "POD": hit / (hit + miss) if hit + miss else np.nan,
        "FAR": fa / (hit + fa) if hit + fa else np.nan,
        "CSI": hit / (hit + miss + fa) if hit + miss + fa else np.nan,
        "BIAS": (hit + fa) / (hit + miss) if hit + miss else np.nan,
        "ACC": (hit + cn) / n if n else np.nan,
    }


def tolerant_csi(g: pd.DataFrame, thr: float) -> float:
    """앞뒤 1시간 허용 CSI. g는 한 지점·한 출처·한 리드의 연속 시계열."""
    g = g.set_index("valid").sort_index().asfreq("h")
    f_win = g["f_p"].rolling(3, center=True, min_periods=1).max()
    o_win = g["obs_p"].rolling(3, center=True, min_periods=1).max()
    oy, fy = g["obs_p"] >= thr, g["f_p"] >= thr
    hit = int((oy & (f_win >= thr)).sum())
    miss = int((oy & ~(f_win >= thr)).sum())
    fa = int((fy & ~(o_win >= thr)).sum())
    return hit, miss, fa


def six_hour(g: pd.DataFrame) -> pd.DataFrame:
    g = g.set_index("valid").sort_index().asfreq("h")
    return pd.DataFrame({
        "f6": g["f_p"].rolling(6, min_periods=6).sum(),
        "o6": g["obs_p"].rolling(6, min_periods=6).sum(),
    }).dropna()


def fmt(x, n=None):
    if n is not None and n < MIN_EVENTS:
        return "표본 부족" if np.isnan(x) else f"{x:.2f}*"
    return "-" if pd.isna(x) else f"{x:.2f}"


def evaluate(m: pd.DataFrame) -> dict:
    res = {"summary": [], "hourly": [], "sixh": [], "regime": [], "tail": []}
    for (src, lead), g in m.groupby(["source", "lead"]):
        t = g.dropna(subset=["f_t", "obs_t"])
        err = t["f_t"] - t["obs_t"]
        res["summary"].append({"source": src, "lead": lead, "n": len(g),
                               "T_MAE": err.abs().mean(), "T_bias": err.mean()})
        p = g.dropna(subset=["f_p"])
        for thr in HOURLY_THR:
            c = contingency(p["f_p"], p["obs_p"], thr)
            h = mi = fa = 0
            for _, gs in p.groupby("station"):
                a, b, d = tolerant_csi(gs[["valid", "f_p", "obs_p"]], thr)
                h, mi, fa = h + a, mi + b, fa + d
            c["CSI±1h"] = h / (h + mi + fa) if h + mi + fa else np.nan
            res["hourly"].append({"source": src, "lead": lead, "thr": thr, **c})
        six = pd.concat([six_hour(gs[["valid", "f_p", "obs_p"]]) for _, gs in p.groupby("station")])
        for thr in SIXH_THR:
            c = contingency(six["f6"], six["o6"], thr)
            res["sixh"].append({"source": src, "lead": lead, "thr": thr, **c})
        # 극한 꼬리: 관측 6시간 강수 상위 사례에서 예보가 관측의 몇 %였나
        top = six[six["o6"] >= 30]
        res["tail"].append({"source": src, "lead": lead, "cases": len(top),
                            "median_ratio": (top["f6"] / top["o6"]).median() if len(top) else np.nan,
                            "under_half": int((top["f6"] < 0.5 * top["o6"]).sum())})
        for reg, gr in p.groupby("regime"):
            c = contingency(gr["f_p"], gr["obs_p"], 1.0)
            tt = gr.dropna(subset=["f_t", "obs_t"])
            res["regime"].append({"source": src, "lead": lead, "regime": reg, "n": len(gr),
                                  "events": c["events"], "CSI1": c["CSI"], "POD1": c["POD"],
                                  "T_MAE": (tt["f_t"] - tt["obs_t"]).abs().mean()})
    return {k: pd.DataFrame(v) for k, v in res.items()}


def worst_cases(m: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """관측 6시간 강수가 가장 컸던 시점과 각 출처 D1 예보를 나란히."""
    rows = []
    d1 = m[m["lead"] == "D1"]
    for (st, src), g in d1.groupby(["station", "source"]):
        s = six_hour(g[["valid", "f_p", "obs_p"]]).reset_index()
        s["station"], s["source"] = st, src
        rows.append(s)
    if not rows:
        return pd.DataFrame()
    s = pd.concat(rows)
    piv = s.pivot_table(index=["station", "valid", "o6"], columns="source", values="f6").reset_index()
    piv = piv.sort_values("o6", ascending=False)
    # 같은 호우가 6시간 창마다 반복되지 않게 지점별 24시간 안의 중복을 지운다.
    keep, seen = [], []
    for _, r in piv.iterrows():
        if any(r["station"] == st and abs((r["valid"] - v).total_seconds()) < 86400 for st, v in seen):
            continue
        seen.append((r["station"], r["valid"]))
        keep.append(r)
        if len(keep) == k:
            break
    return pd.DataFrame(keep)


# ---------------------------------------------------------------- 보고서
def table(df: pd.DataFrame, cols: list[str], ncol: str | None = None) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    lines = []
    for _, r in df.iterrows():
        n = r[ncol] if ncol else None
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(fmt(v, n if c in ("POD", "FAR", "CSI", "CSI±1h", "BIAS", "CSI1", "POD1", "median_ratio") else None))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def report(m: pd.DataFrame, r: dict, cases: pd.DataFrame, period: str) -> str:
    out = [f"# 기준 검증 보고서 ({datetime.now():%Y-%m-%d %H:%M})\n",
           f"기간: {period}. 지점: {', '.join(sorted(m['station'].unique()))}. "
           f"`*`는 사례 {MIN_EVENTS}건 미만이라 믿기 어려운 값.\n",
           "## 기온\n", table(r["summary"], ["source", "lead", "n", "T_MAE", "T_bias"]),
           "\n## 시간 강수 (CSI가 주 지표, ACC는 함정 확인용)\n"]
    for thr in HOURLY_THR:
        part = r["hourly"][r["hourly"]["thr"] == thr]
        out += [f"\n### ≥ {thr} mm/h\n",
                table(part, ["source", "lead", "events", "POD", "FAR", "CSI", "CSI±1h", "BIAS", "ACC"], "events")]
    out.append("\n## 6시간 누적 강수 (호우)\n")
    for thr in SIXH_THR:
        part = r["sixh"][r["sixh"]["thr"] == thr]
        out += [f"\n### ≥ {thr} mm/6h\n",
                table(part, ["source", "lead", "events", "POD", "FAR", "CSI", "BIAS"], "events")]
    out += ["\n## 극한 꼬리: 관측 6시간 30mm 이상일 때 예보/관측 비율\n",
            "1보다 작으면 과소예측. under_half는 예보가 관측의 절반도 안 된 사례 수.\n\n",
            table(r["tail"], ["source", "lead", "cases", "median_ratio", "under_half"], "cases"),
            "\n## 풍향 레짐별 (≥1 mm/h)\n",
            "남풍계는 남해 수증기가 산지에 부딪히는 경우, 동풍계는 동해안 지형성 호우 후보.\n\n",
            table(r["regime"].sort_values(["regime", "source", "lead"]),
                  ["regime", "source", "lead", "n", "events", "POD1", "CSI1", "T_MAE"], "events")]
    if len(cases):
        cols = ["station", "valid", "o6"] + [c for c in cases.columns if c not in ("station", "valid", "o6")]
        out += ["\n## 관측 6시간 강수 상위 사례 (D1 예보)\n", table(cases, cols)]
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--since")
    ap.add_argument("--dump", action="store_true", help="매칭된 원자료를 matched.csv.gz로 저장")
    a = ap.parse_args(argv)

    obs = load_obs(a.data)
    fc = pd.concat([load_kma(a.data), load_openmeteo(a.data)], ignore_index=True)
    if fc.empty:
        raise SystemExit("예보 파일이 없음")
    m = fc.merge(obs, on=["station", "valid"], how="inner")
    if a.since:
        m = m[m["valid"] >= pd.Timestamp(a.since)]
    m["regime"] = regime(m["obs_wd"], m["obs_ws"])
    period = f"{m['valid'].min():%Y-%m-%d} ~ {m['valid'].max():%Y-%m-%d}"
    r = evaluate(m)
    cases = worst_cases(m)

    a.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    (a.out / f"verify_{stamp}.md").write_text(report(m, r, cases, period), encoding="utf-8")
    (a.out / "latest.md").write_text(report(m, r, cases, period), encoding="utf-8")
    for k, df in r.items():
        df.to_csv(a.out / f"verify_{k}.csv", index=False)
    if a.dump:
        m.to_csv(a.out / "matched.csv.gz", index=False)
    print(f"매칭 {len(m)}행, 기간 {period} → {a.out / 'latest.md'}")


if __name__ == "__main__":
    main()
