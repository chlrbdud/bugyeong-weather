"""예보·관측·성적표를 정적 웹페이지 한 장(docs/index.html)으로 만든다.

GitHub Pages를 'main 브랜치 /docs'로 켜 두면 워크플로가 돌 때마다 갱신된다.
자료가 없는 부분은 비워 두고 나머지만 그린다.

사용법: python -m web.build
"""
import argparse
import json
import shutil
import math
import re
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("template.html")
KOR = {"busan": "부산", "ulsan": "울산", "changwon": "창원"}


def clean(x):
    """JSON에 NaN·numpy 값이 섞이지 않게."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.strftime("%Y-%m-%d %H:%M")
    return x


def forecast(root: Path) -> dict:
    f = root / "forecasts" / "latest.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    out = {}
    for st, g in df.groupby("station"):
        out[st] = {"name": KOR.get(st, st), "rows": clean(g.drop(columns=["station"]).to_dict("records"))}
    mode = df["모드"].iloc[0] if "모드" in df.columns else "보정모델"
    return {"stations": out, "mode": mode,
            "made": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")}


def latest_obs(root: Path, folder: str) -> tuple[pd.DataFrame, str | None]:
    files = sorted((root / "data" / folder).glob("*.csv*"))
    if not files:
        return pd.DataFrame(), None
    df = pd.read_csv(files[-1])
    if df.empty:
        return df, None
    t = df["tm"].max()
    return df[df["tm"] == t], t


def aws(root: Path) -> dict:
    df, t = latest_obs(root, "aws")
    meta = root / "data" / "meta" / "aws_stations.csv"
    if df.empty or not meta.exists():
        return {}
    m = df.merge(pd.read_csv(meta)[["STN", "LON", "LAT"]], on="STN", how="inner")
    rn = next((c for c in ["RN-60M", "RN_60M", "RN60"] if c in m.columns), None)
    pts = [{"stn": int(r["STN"]), "lat": r["LAT"], "lon": r["LON"],
            "rn": r[rn] if rn else None, "ta": r.get("TA"), "ws": r.get("WS10", r.get("WS1"))}
           for _, r in m.iterrows()]
    return {"time": t, "points": clean(pts)}


def buoy(root: Path) -> dict:
    df, t = latest_obs(root, "buoy")
    if df.empty:
        return {}
    keep = [c for c in ["STN", "WH_SIG", "WH_MAX", "WS", "WD", "TA", "TW", "PA"] if c in df.columns]
    return {"time": t, "cols": keep, "rows": clean(df[keep].to_dict("records"))}


def scores(root: Path) -> dict:
    rep = root / "reports"
    out = {}
    f = rep / "model_scores.json"
    if f.exists():
        out["model"] = clean(json.loads(f.read_text(encoding="utf-8")))
    f = rep / "verify_hourly.csv"
    if f.exists():
        h = pd.read_csv(f)
        out["baseline"] = clean(h[[c for c in ["source", "lead", "thr", "events", "CSI", "POD", "FAR", "BIAS"]
                                   if c in h.columns]].to_dict("records"))
    f = rep / "verify_summary.csv"
    if f.exists():
        out["temp"] = clean(pd.read_csv(f).to_dict("records"))
    return out


def md_to_html(md: str) -> str:
    """보고서 마크다운의 제목·목록·표·문단만 옮긴다."""
    html, table = [], []

    def flush():
        if not table:
            return
        rows = [r for r in table if not re.match(r"^\|[\s\-|:]+\|$", r)]
        cells = [[escape(c.strip()) for c in r.strip("|").split("|")] for r in rows]
        html.append("<div class='tw'><table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells[0])
                    + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                                                       for r in cells[1:]) + "</tbody></table></div>")
        table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        t = escape(line.strip())
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
        if not t:
            continue
        if t.startswith("# "):
            html.append(f"<h4>{t[2:]}</h4>")
        elif t.startswith("## "):
            html.append(f"<h5>{t[3:]}</h5>")
        elif t.startswith("- "):
            html.append(f"<p class='li'>• {t[2:]}</p>")
        else:
            html.append(f"<p>{t}</p>")
    flush()
    return "".join(html)


def reports(root: Path) -> list[dict]:
    out = []
    for name, title in [("revisions_latest.md", "기상청 예보는 얼마나 늦게 고쳐지나"),
                        ("spatial_latest.md", "관측소 3곳이 놓친 호우"),
                        ("model_latest.md", "보정 모델 평가 전문"),
                        ("latest.md", "기준 검증 전문")]:
        f = root / "reports" / name
        if f.exists():
            out.append({"title": title, "html": md_to_html(f.read_text(encoding="utf-8"))})
    return out


def radar(root: Path, out: Path) -> dict:
    j, png = root / "forecasts" / "radar.json", root / "forecasts" / "radar.png"
    if not (j.exists() and png.exists()):
        return {}
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(png, out / "radar.png")
    d = json.loads(j.read_text(encoding="utf-8"))
    d["src"] = "radar.png?v=" + d["time"].replace(" ", "").replace(":", "").replace("-", "")
    return d


def build(root: Path, out: Path) -> Path:
    payload = {"radar": radar(root, out), "built": datetime.now().strftime("%Y-%m-%d %H:%M"), "forecast": forecast(root),
               "aws": aws(root), "buoy": buoy(root), "scores": scores(root), "reports": reports(root)}
    js = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / ".nojekyll").write_text("")
    return out / "index.html"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    a = ap.parse_args(argv)
    print(f"→ {build(a.root, a.out)}")


if __name__ == "__main__":
    main()
