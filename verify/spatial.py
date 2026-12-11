"""관측소 3곳(ASOS)이 놓친 호우가 얼마나 되는지 AWS로 센다.

ASOS 3지점 중 어디에도 1mm 이상 비가 안 왔는데, 부울경 AWS 어딘가에는 시간당 10mm 이상 온 시각 = '사이에 숨은 호우'.
이 비율이 크면 3지점 검증 점수만 보고 '이겼다'고 말하면 안 된다는 뜻이다.

사용법: python -m verify.spatial
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from verify.baseline import load_obs

ROOT = Path(__file__).resolve().parent.parent
RN_COLS = ["RN-60M", "RN_60M", "RN60", "RN-60"]


def load_aws(data: Path) -> pd.DataFrame:
    files = sorted((data / "aws").glob("*.csv*"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files])
    col = next((c for c in RN_COLS if c in df.columns), None)
    if col is None:
        raise SystemExit(f"AWS 1시간 강수 열을 못 찾음: {list(df.columns)}")
    df["valid"] = pd.to_datetime(df["tm"])
    df["rn60"] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)
    return df[["valid", "STN", "rn60"]]


def hidden_heavy(aws: pd.DataFrame, obs: pd.DataFrame, thr: float = 10.0) -> pd.DataFrame:
    a = aws.groupby("valid").agg(aws_max=("rn60", "max"), aws_n=("STN", "nunique"),
                                 aws_n_heavy=("rn60", lambda s: int((s >= thr).sum())))
    o = obs.groupby("valid")["obs_p"].max().rename("asos_max")
    m = a.join(o, how="inner")
    m["heavy_somewhere"] = m["aws_max"] >= thr
    m["hidden"] = m["heavy_somewhere"] & (m["asos_max"] < 1)
    return m.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    aws, obs = load_aws(a.data), load_obs(a.data)
    if aws.empty or obs.empty:
        print("AWS 또는 ASOS 자료 없음")
        return
    m = hidden_heavy(aws, obs)
    heavy = m[m["heavy_somewhere"]]
    lines = [f"# 관측소 사이에 숨은 호우 ({datetime.now():%Y-%m-%d %H:%M})\n\n",
             f"기간 {m['valid'].min():%Y-%m-%d} ~ {m['valid'].max():%Y-%m-%d}, "
             f"AWS 지점 수 중앙값 {int(m['aws_n'].median())}개.\n\n",
             f"- 부울경 AWS 어딘가에 시간당 10mm 이상: {len(heavy)}시각\n"]
    if len(heavy):
        lines.append(f"- 그중 ASOS 3지점 모두 1mm 미만이었던 시각: {int(heavy['hidden'].sum())} "
                     f"({heavy['hidden'].mean():.0%})\n")
        if len(heavy) < 20:
            lines.append("\n표본 20건 미만 — 경향만 참고.\n")
        top = m[m["hidden"]].nlargest(10, "aws_max")
        if len(top):
            lines.append("\n| 시각 | AWS 최대(mm/h) | 10mm 이상 지점 수 | ASOS 최대 |\n|---|---|---|---|\n")
            for _, r in top.iterrows():
                lines.append(f"| {r['valid']:%Y-%m-%d %H시} | {r['aws_max']:.1f} | {r['aws_n_heavy']} | "
                             f"{r['asos_max']:.1f} |\n")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "spatial_latest.md").write_text("".join(lines), encoding="utf-8")
    print(f"→ {a.out / 'spatial_latest.md'}")


if __name__ == "__main__":
    main()
