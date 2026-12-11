"""기상청 단기예보(getVilageFcst) 저장.

지난 예보는 API에 거의 남지 않으므로 매일 돌려서 쌓아야 한다.
사용법:
    python -m collectors.kma_forecast            # 지금 기준 가장 최근 발표분
    python -m collectors.kma_forecast 20261211 0500
"""
import sys
from datetime import timedelta

import pandas as pd

from collectors.common import DATA, STATIONS, get_json, latlon_to_grid, now_kst, service_key

URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"
BASE_TIMES = ["0200", "0500", "0800", "1100", "1400", "1700", "2000", "2300"]


def latest_base(now=None) -> tuple[str, str]:
    """발표 후 약 10분 뒤부터 조회 가능하므로 15분 여유를 둔다."""
    now = (now or now_kst()) - timedelta(minutes=15)
    for bt in reversed(BASE_TIMES):
        if now.strftime("%H%M") >= bt:
            return now.strftime("%Y%m%d"), bt
    prev = now - timedelta(days=1)
    return prev.strftime("%Y%m%d"), "2300"


def fetch(base_date: str, base_time: str, nx: int, ny: int) -> list[dict]:
    rows, page = [], 1
    while True:
        js = get_json(URL, {
            "serviceKey": service_key(), "pageNo": page, "numOfRows": 1000,
            "dataType": "JSON", "base_date": base_date, "base_time": base_time,
            "nx": nx, "ny": ny,
        })
        header = js["response"]["header"]
        if header["resultCode"] != "00":
            raise RuntimeError(f"KMA 오류 {header}")
        body = js["response"]["body"]
        rows += body["items"]["item"]
        if len(rows) >= int(body["totalCount"]):
            return rows
        page += 1


def main(argv):
    base_date, base_time = (argv[0], argv[1]) if len(argv) >= 2 else latest_base()
    frames = []
    for key, st in STATIONS.items():
        nx, ny = latlon_to_grid(st["lat"], st["lon"])
        df = pd.DataFrame(fetch(base_date, base_time, nx, ny))
        df.insert(0, "station", key)
        frames.append(df)
        print(f"[KMA] {st['name']} {base_date} {base_time} nx={nx} ny={ny} rows={len(df)}")
    # 하루 8회 수집이라 용량을 줄이려고 gzip으로 저장한다 (pandas가 그대로 읽는다).
    out = DATA / "kma_forecast" / base_date[:4] / f"{base_date}_{base_time}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).drop(columns=["nx", "ny"], errors="ignore").to_csv(out, index=False, encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
