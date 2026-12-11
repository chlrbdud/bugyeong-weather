"""ASOS 시간별 관측(정답값) 저장. 전날까지만 조회된다.

사용법:
    python -m collectors.asos                      # 최근 3일(어제 포함) 갱신
    python -m collectors.asos 20210101 20261210    # 기간 백필 (월 단위로 나눠 호출)
"""
import sys
from datetime import datetime, timedelta

import pandas as pd

from collectors.common import DATA, STATIONS, get_json, now_kst, service_key

URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"


def fetch(stn: int, start: str, end: str) -> list[dict]:
    rows, page = [], 1
    while True:
        js = get_json(URL, {
            "serviceKey": service_key(), "pageNo": page, "numOfRows": 999,
            "dataType": "JSON", "dataCd": "ASOS", "dateCd": "HR",
            "startDt": start, "startHh": "00", "endDt": end, "endHh": "23",
            "stnIds": stn,
        })
        header = js["response"]["header"]
        if header["resultCode"] == "03":  # NO_DATA
            return rows
        if header["resultCode"] != "00":
            raise RuntimeError(f"ASOS 오류 {header}")
        body = js["response"]["body"]
        rows += body["items"]["item"]
        if len(rows) >= int(body["totalCount"]):
            return rows
        page += 1


def month_chunks(start: datetime, end: datetime):
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield cur, min(end, nxt - timedelta(days=1))
        cur = nxt


def save(df: pd.DataFrame):
    """월별 파일로 병합 저장(중복 시각은 새 값 우선)."""
    df["month"] = df["tm"].str[:7]
    for (key, month), part in df.groupby(["station", "month"]):
        out = DATA / "asos" / key / f"{month}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        part = part.drop(columns="month")
        if out.exists():
            part = pd.concat([pd.read_csv(out, dtype=str), part.astype(str)])
        part.drop_duplicates("tm", keep="last").sort_values("tm").to_csv(out, index=False)


def main(argv):
    if len(argv) >= 2:
        start, end = datetime.strptime(argv[0], "%Y%m%d"), datetime.strptime(argv[1], "%Y%m%d")
    else:
        y = now_kst().replace(tzinfo=None) - timedelta(days=1)
        start, end = y - timedelta(days=2), y
    for key, st in STATIONS.items():
        for a, b in month_chunks(start, end):
            rows = fetch(st["stn"], a.strftime("%Y%m%d"), b.strftime("%Y%m%d"))
            print(f"[ASOS] {st['name']} {a:%Y-%m-%d}~{b:%Y-%m-%d} rows={len(rows)}")
            if rows:
                df = pd.DataFrame(rows)
                df.insert(0, "station", key)
                save(df)


if __name__ == "__main__":
    main(sys.argv[1:])
