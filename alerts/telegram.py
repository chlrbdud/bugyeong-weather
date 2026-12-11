"""텔레그램 알림.

보내는 것:
  - 폭우 경보 구간: P(≥10mm/h) ≥ 50% 인 연속 시간대 (지점별)
  - 만조 겹침: 강한 비와 만조(±2h)가 겹치는 시간대
  - 레이더 3시간 이내 강한 비: 레이더 외삽 P(≥10) ≥ 40% 또는 시간 강수 ≥ 10mm
  - 실측 폭우: 부울경 AWS 어느 곳이든 1시간 30mm 이상 (방금 관측)

같은 종류·지점·시작 시각 알림은 6시간 안에 다시 보내지 않는다 (data/alerts_state.json).

환경변수: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (둘 다 GitHub Secrets), SITE_URL(선택)
사용법: python -m alerts.telegram [--dry-run] [--test]
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"busan": "부산", "ulsan": "울산", "changwon": "창원"}
QUIET_H = 6


def spans(df: pd.DataFrame, flag: str):
    """flag 가 참인 연속 시간대 → (station, 시작, 끝, 행들)."""
    out = []
    for st, g in df.sort_values("valid").groupby("station"):
        g = g[g[flag].fillna(False).astype(bool)]
        if g.empty:
            continue
        run = [g.iloc[0]]
        for _, r in list(g.iterrows())[1:]:
            if r["valid"] - run[-1]["valid"] <= pd.Timedelta(hours=1):
                run.append(r)
            else:
                out.append((st, run))
                run = [r]
        out.append((st, run))
    return [(st, rs[0]["valid"], rs[-1]["valid"], pd.DataFrame(rs)) for st, rs in out]


def hm(t):
    return pd.Timestamp(t).strftime("%-d일 %H시")


def collect(root: Path, now: pd.Timestamp) -> list[dict]:
    msgs = []
    f = root / "forecasts" / "latest.csv"
    if f.exists():
        fc = pd.read_csv(f, parse_dates=["valid"])
        fc = fc[(fc["valid"] > now) & (fc["valid"] <= now + pd.Timedelta(hours=48))]
        if "P10_경보" in fc:
            for st, a, b, g in spans(fc, "P10_경보"):
                msgs.append({"key": f"heavy|{st}|{a:%Y%m%d%H}", "level": 2,
                             "text": f"🌧 {NAMES.get(st, st)} {hm(a)}~{hm(b)} 시간당 10mm 이상 가능성 최대 "
                                     f"{g['P10'].max():.0%} (많으면 시간당 {g['강수_q90'].max():.0f}mm)"})
        if "만조겹침" in fc:
            for st, a, b, g in spans(fc, "만조겹침"):
                msgs.append({"key": f"tide|{st}|{a:%Y%m%d%H}", "level": 2,
                             "text": f"🌊 {NAMES.get(st, st)} {hm(a)}~{hm(b)} 강한 비와 만조가 겹침 — 해안 저지대 침수 주의"})
    r = root / "data" / "radar" / "nowcast_latest.csv"
    if r.exists():
        rd = pd.read_csv(r, parse_dates=["valid"])
        if not rd.empty and now - pd.Timestamp(rd["radar_tm"].iloc[0]) <= pd.Timedelta(minutes=40):
            hit = rd[(rd["radar_p10"] >= 0.4) | (rd["radar_amt"] >= 10)]
            for st, g in hit.groupby("station"):
                a = g["valid"].min()
                msgs.append({"key": f"radar|{st}|{a:%Y%m%d%H}", "level": 3,
                             "text": f"⚡ 레이더: {NAMES.get(st, st)}에 {hm(a - pd.Timedelta(hours=1))}~{hm(g['valid'].max())} "
                                     f"강한 비구름 접근 (시간당 최대 {g['radar_amt'].max():.0f}mm, "
                                     f"10mm 이상 면적 {g['radar_p10'].max():.0%})"})
    aws_dir = root / "data" / "aws"
    files = sorted(aws_dir.glob("*.csv.gz")) if aws_dir.exists() else []
    if files:
        a = pd.read_csv(files[-1])
        rn = next((c for c in a.columns if c.upper().replace("_", "-") in ("RN-60M", "RN60")), None)
        if rn and "tm" in a:
            a["tm"] = pd.to_datetime(a["tm"].astype(str), errors="coerce")
            last = a["tm"].max()
            if pd.notna(last) and now - last <= pd.Timedelta(hours=2):
                cur = a[(a["tm"] == last) & (pd.to_numeric(a[rn], errors="coerce") >= 30)]
                for _, x in cur.iterrows():
                    nm = x.get("STN_KO") or x.get("name") or f"AWS {x['STN']}"
                    msgs.append({"key": f"obs|{x['STN']}|{last:%Y%m%d%H}", "level": 3,
                                 "text": f"🚨 실측: {nm} 지점 1시간 {float(x[rn]):.0f}mm ({last:%H:%M} 기준)"})
    return msgs


def load_state(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def fresh(msgs, state, now):
    cut = now - pd.Timedelta(hours=QUIET_H)
    out = [m for m in msgs if m["key"] not in state or pd.Timestamp(state[m["key"]]) < cut]
    keep = {k: v for k, v in state.items() if pd.Timestamp(v) >= now - pd.Timedelta(days=3)}
    return out, keep


def send(text: str) -> None:
    import requests
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 가 없음 (GitHub Secrets 확인)")
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json={"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        # 토큰이 오류 메시지에 섞여 나오지 않게 본문만 찍는다
        raise SystemExit(f"텔레그램 전송 실패 {r.status_code}: {r.text[:200]}")


def run(root: Path = ROOT, now=None, dry=False, sender=send) -> list[str]:
    now = pd.Timestamp(now or datetime.now()).floor("min")
    sp = root / "data" / "alerts_state.json"
    msgs, state = fresh(collect(root, now), load_state(sp), now)
    if not msgs:
        print("[ALERT] 새 알림 없음")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(state, ensure_ascii=False, indent=0))
        return []
    msgs.sort(key=lambda m: -m["level"])
    body = "\n".join(m["text"] for m in msgs)
    url = os.environ.get("SITE_URL")
    text = f"[부울경 예보 {now:%m/%d %H:%M}]\n{body}" + (f"\n{url}" if url else "")
    if dry:
        print(text)
    else:
        sender(text)
        for m in msgs:
            state[m["key"]] = now.isoformat()
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(state, ensure_ascii=False, indent=0))
    print(f"[ALERT] {len(msgs)}건 {'(시험 출력)' if dry else '전송'}")
    return [m["text"] for m in msgs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true", help="연결 확인용 메시지 한 통")
    a = ap.parse_args(argv)
    if a.test:
        send("부울경 예보 봇 연결 확인 ✅")
        print("전송함")
        return
    run(dry=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
