"""기상청 API허브(apihub.kma.go.kr) 관측 수집: 부울경 AWS + 해양기상부이.

둘 다 텍스트 응답이라 '#'으로 시작하는 머리줄에서 열 이름을 읽어 해석한다.
열 이름을 못 찾으면 원문 앞부분을 data/_debug/에 남기고 실패한다 (조용히 틀린 값을 쌓지 않기 위함).

- AWS: 매 정시 1분 자료(전국)를 한 번에 받아 부울경 지점만 남긴다. RN-60m(지난 60분 강수)이 시간 강수량이다.
- 부이: 매 정시 전 지점(약 46개)을 그대로 남긴다. 남해·동해 상류 관측용.

사용법:
    python -m collectors.kma_hub recent              # 최근 6시간 (빠진 시각만)
    python -m collectors.kma_hub backfill 20240101 20261210 [--max-calls 3000]
    python -m collectors.kma_hub probe               # 응답 원문 앞부분만 출력 (해석 확인용)

환경변수: KMA_APIHUB_KEY (API허브 authKey)
"""
import argparse
import os
import re
import time
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import requests

from collectors.common import DATA, now_kst

BASE = "https://apihub.kma.go.kr/api/typ01"
AWS_URL = f"{BASE}/cgi-bin/url/nph-aws2_min"
BUOY_URL = f"{BASE}/url/kma_buoy.php"
STN_URL = f"{BASE}/url/stn_inf.php"

# 부울경 범위 (경남 동부 포함). 지점 목록을 못 받으면 전국을 저장한다.
BBOX = {"lat": (34.85, 35.95), "lon": (128.35, 129.50)}
MISSING = {-99.0, -999.0, -9999.0, -99.9, -99.99}
TIME_COLS = ["YYMMDDHHMI", "YYYYMMDDHHMI", "TM", "KST", "DATE"]


class ParseError(RuntimeError):
    pass


def hub_key() -> str:
    key = os.environ.get("KMA_APIHUB_KEY", "").strip()
    if not key:
        raise SystemExit("환경변수 KMA_APIHUB_KEY가 비어 있음 (API허브 authKey)")
    return key


def get_text(url: str, params: dict, retries: int = 4, timeout: int = 60) -> str:
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params={**params, "authKey": hub_key()}, timeout=timeout)
            if r.status_code in (401, 403):
                raise SystemExit(f"API허브 인증 실패 {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            r.encoding = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else "euc-kr"
            return r.text
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"요청 실패: {url} :: {last}")


# ---------------------------------------------------------------- 텍스트 해석
def _split(line: str) -> list[str]:
    line = line.strip().rstrip("=").strip().rstrip(",")
    if "," in line:
        return [t.strip() for t in line.split(",")]
    return line.split()


def _is_num(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


def parse_text(text: str) -> pd.DataFrame:
    lines = [l for l in text.splitlines() if l.strip()]
    data = [_split(l) for l in lines if not l.lstrip().startswith("#")]
    data = [r for r in data if r and _is_num(r[0])]
    if "#START7777" in text and "#7777END" not in text:
        raise ParseError("응답이 중간에 잘림 (#7777END 없음)")
    if not data:
        if "#7777END" in text:
            return pd.DataFrame()          # 정상 응답인데 자료 없음
        raise ParseError("자료 줄 없음")
    width = pd.Series([len(r) for r in data]).mode()[0]
    header = None
    for l in lines:
        if not l.lstrip().startswith("#"):
            continue
        toks = _split(l.lstrip("#"))
        if len(toks) == width and not all(_is_num(t) for t in toks) \
                and any(t.upper() in ("STN", "STN_ID", "STNID") for t in toks):
            header = [t.upper() for t in toks]
    if header is None or len(set(header)) < len(header):
        # 열 이름 줄에 같은 이름이 겹치면(부이: WS1 WS1, WH WH WH) 번호 설명 쪽을 우선
        # 부이처럼 '#  2. STN     : 설명' 식으로 열을 번호 매겨 설명만 하는 형식
        numbered = []
        for l in lines:
            m = re.match(r"^#\s*(\d+)\.\s*([A-Za-z][A-Za-z0-9_\-]*)\s*:", l)
            if m:
                numbered.append((int(m.group(1)), m.group(2).upper()))
        numbered = [n for _, n in sorted(dict(numbered).items())] if numbered else []
        if len(numbered) == width and any(t in ("STN", "STN_ID", "STNID") for t in numbered):
            header = numbered
    if header is None:
        raise ParseError(f"열 이름 줄을 못 찾음 (자료 폭 {width})")
    seen = {}
    for i, h in enumerate(header):           # 그래도 겹치면 _2, _3 붙여 구분
        seen[h] = seen.get(h, 0) + 1
        if seen[h] > 1:
            header[i] = f"{h}_{seen[h]}"
    df = pd.DataFrame([r for r in data if len(r) == width], columns=header)
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() > 0.9:
            df[c] = v.where(~v.isin(MISSING))
    tcol = next((c for c in TIME_COLS if c in df.columns), None)
    if tcol is None:
        raise ParseError("시각 열 없음")
    df["tm"] = pd.to_datetime(df[tcol].astype("int64").astype(str).str[:12], format="%Y%m%d%H%M",
                              errors="coerce")
    df = df.rename(columns={"STN_ID": "STN", "STNID": "STN"})
    df["STN"] = df["STN"].astype("int64")
    return df.dropna(subset=["tm"])


def dump_debug(name: str, text: str):
    d = DATA / "_debug"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.txt").write_text("\n".join(text.splitlines()[:40]), encoding="utf-8")


# ---------------------------------------------------------------- 지점
def aws_stations() -> set[int] | None:
    cache = DATA / "meta" / "aws_stations.csv"
    if cache.exists():
        return set(pd.read_csv(cache)["STN"])
    try:
        txt = get_text(STN_URL, {"inf": "AWS", "stn": "", "tm": now_kst().strftime("%Y%m%d%H00"), "help": 1})
        df = parse_text_station(txt)
    except (Exception, SystemExit) as e:  # noqa: BLE001  (403 = 지점정보 API 활용신청 안 됨)
        print(f"[AWS] 지점 목록 실패 → 이번엔 전국 저장, 지도에 위치 표시 불가: {e}")
        return None
    m = df["LAT"].between(*BBOX["lat"]) & df["LON"].between(*BBOX["lon"])
    sel = df[m]
    cache.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(cache, index=False)
    print(f"[AWS] 부울경 지점 {len(sel)}개 저장")
    return set(sel["STN"])


def parse_text_station(text: str) -> pd.DataFrame:
    """지점정보는 시각 열이 없고 지점명에 공백이 섞일 수 있어 앞쪽 숫자 열만 쓴다."""
    lines = [l for l in text.splitlines() if l.strip()]
    header = None
    for l in lines:
        if l.lstrip().startswith("#"):
            toks = [t.upper() for t in _split(l.lstrip("#"))]
            toks = ["STN" if t in ("STN_ID", "STNID") else t for t in toks]
            if "STN" in toks and "LON" in toks and "LAT" in toks and ":" not in toks:
                header = toks
    if header is None:
        raise ParseError("지점정보 머리줄 없음")
    i_s, i_lo, i_la = header.index("STN"), header.index("LON"), header.index("LAT")
    rows = []
    for l in lines:
        if l.lstrip().startswith("#"):
            continue
        t = _split(l)
        try:
            rows.append({"STN": int(t[i_s]), "LON": float(t[i_lo]), "LAT": float(t[i_la])})
        except (ValueError, IndexError):
            continue
    if not rows:
        raise ParseError("지점정보 자료 없음")
    return pd.DataFrame(rows).drop_duplicates("STN", keep="last")


# ---------------------------------------------------------------- 저장
def save_monthly(df: pd.DataFrame, folder: str):
    df = df.copy()
    df["month"] = df["tm"].dt.strftime("%Y-%m")
    for month, part in df.groupby("month"):
        out = DATA / folder / f"{month}.csv.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        part = part.drop(columns="month")
        part["tm"] = part["tm"].dt.strftime("%Y-%m-%d %H:%M")
        if out.exists():
            part = pd.concat([pd.read_csv(out), part])
        part.drop_duplicates(["tm", "STN"], keep="last").sort_values(["tm", "STN"]).to_csv(out, index=False)


def have_hours(folder: str, hours: list[datetime]) -> set[str]:
    months = {h.strftime("%Y-%m") for h in hours}
    got = set()
    for m in months:
        f = DATA / folder / f"{m}.csv.gz"
        if f.exists():
            got |= set(pd.read_csv(f, usecols=["tm"])["tm"])
    return got


# ---------------------------------------------------------------- 수집
def _get_parsed(name: str, url: str, params: dict, tries: int = 3) -> pd.DataFrame:
    """응답이 중간에 잘려 오면(서버가 느릴 때 종종) 몇 번 다시 받는다."""
    for i in range(tries):
        txt = get_text(url, params)
        try:
            return parse_text(txt)
        except ParseError as e:
            if "잘림" in str(e) and i < tries - 1:
                print(f"  {name}: {e} → 다시 받기 ({i + 2}/{tries})", flush=True)
                time.sleep(5 * (i + 1))
                continue
            dump_debug(name, txt)
            raise


def fetch_aws(h: datetime, stations: set[int] | None) -> pd.DataFrame:
    tm = h.strftime("%Y%m%d%H%M")
    df = _get_parsed("aws", AWS_URL, {"tm1": tm, "tm2": tm, "stn": 0, "disp": 1, "help": 1})
    if stations is not None and not df.empty:
        df = df[df["STN"].isin(stations)]
    return df


def fetch_buoy(h: datetime) -> pd.DataFrame:
    return _get_parsed("buoy", BUOY_URL, {"tm": h.strftime("%Y%m%d%H%M"), "stn": 0, "help": 1})


def collect(hours: list[datetime], max_calls: int = 10**9) -> int:
    stations = aws_stations()
    total = 0
    for folder, fn in (("aws", lambda h: fetch_aws(h, stations)), ("buoy", fetch_buoy)):
        got = have_hours(folder, hours)
        todo = [h for h in hours if h.strftime("%Y-%m-%d %H:%M") not in got]
        buf, fails, calls = [], 0, 0
        for h in todo:
            if calls >= max_calls:
                break
            calls += 1
            try:
                df = fn(h)
                if not df.empty:
                    buf.append(df)
            except ParseError:
                raise
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"[{folder}] {h:%Y-%m-%d %H:%M} 실패: {e}")
                if fails >= 10:
                    print(f"[{folder}] 연속 실패 10회 — 중단")
                    break
            if len(buf) >= 200:
                save_monthly(pd.concat(buf), folder)
                buf = []
        if buf:
            save_monthly(pd.concat(buf), folder)
        total += calls
        print(f"[{folder}] 남은 {len(todo)}시각 중 {calls}회 호출, 실패 {fails}")
    return total


def hour_range(start: datetime, end: datetime) -> list[datetime]:
    return list(pd.date_range(start, end, freq="h").to_pydatetime())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["recent", "backfill", "probe"])
    ap.add_argument("start", nargs="?")
    ap.add_argument("end", nargs="?")
    ap.add_argument("--max-calls", type=int, default=3000, help="출처(AWS·부이)별 최대 호출 수")
    a = ap.parse_args(argv)
    now = now_kst().replace(tzinfo=None, minute=0, second=0, microsecond=0)
    if a.mode == "probe":
        h = now - timedelta(hours=1)
        tm = h.strftime("%Y%m%d%H%M")
        for name, url, p in [("AWS", AWS_URL, {"tm1": tm, "tm2": tm, "stn": 0, "disp": 1, "help": 1}),
                             ("BUOY", BUOY_URL, {"tm": tm, "stn": 0, "help": 1}),
                             ("STN", STN_URL, {"inf": "AWS", "stn": "", "tm": tm, "help": 1})]:
            txt = get_text(url, p)
            print(f"===== {name} ({len(txt.splitlines())}줄) =====")
            print("\n".join(txt.splitlines()[:12]))
            try:
                df = parse_text_station(txt) if name == "STN" else parse_text(txt)
                print(f"→ 해석 OK: {len(df)}행, 열 {list(df.columns)[:12]}")
                if name == "STN" and len(df):
                    m = df["LAT"].between(*BBOX["lat"]) & df["LON"].between(*BBOX["lon"])
                    print(f"→ 부울경 범위 지점 {int(m.sum())}개")
            except Exception as e:  # noqa: BLE001
                print(f"→ 해석 실패: {e}")
                head = [l for l in txt.splitlines() if l.startswith("#")][-4:]
                print("  마지막 머리줄:", *head, sep="\n  ")
        return
    if a.mode == "recent":
        hours = hour_range(now - timedelta(hours=6), now)
    else:
        s = datetime.strptime(a.start, "%Y%m%d")
        e = datetime.strptime(a.end, "%Y%m%d") + timedelta(hours=23)
        hours = hour_range(s, min(e, now))
    n = collect(hours, a.max_calls)
    print(f"호출 {n}회")


if __name__ == "__main__":
    main()
