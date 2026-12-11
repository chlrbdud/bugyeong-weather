"""공통 설정과 유틸리티."""
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ASOS 지점 (지점번호, 위경도). 좌표는 기상청 예보 격자와 Open-Meteo 조회에 쓴다.
STATIONS = {
    "busan":    {"stn": 159, "name": "부산", "lat": 35.1047, "lon": 129.0320},
    "ulsan":    {"stn": 152, "name": "울산", "lat": 35.5824, "lon": 129.3347},
    "changwon": {"stn": 155, "name": "창원", "lat": 35.1702, "lon": 128.5728},
}


def now_kst() -> datetime:
    return datetime.now(KST)


def service_key() -> str:
    key = os.environ.get("KMA_SERVICE_KEY", "").strip()
    if not key:
        raise SystemExit("환경변수 KMA_SERVICE_KEY가 비어 있음 (공공데이터포털 Decoding 키)")
    return key


def get_json(url: str, params: dict, retries: int = 4, timeout: int = 30) -> dict:
    """재시도 포함 GET. 공공데이터포털은 오류 시 XML을 돌려주므로 그 경우도 잡는다."""
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            if r.text.lstrip().startswith("<"):
                raise RuntimeError(f"XML 응답(인증키/트래픽 오류 가능): {r.text[:300]}")
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"요청 실패: {url} :: {last}")


def latlon_to_grid(lat: float, lon: float) -> tuple[int, int]:
    """위경도 → 기상청 동네예보 격자(nx, ny). 기상청 공개 LCC 변환식."""
    RE, GRID = 6371.00877, 5.0
    SLAT1, SLAT2, OLON, OLAT = 30.0, 60.0, 126.0, 38.0
    XO, YO = 43, 136
    D = math.pi / 180.0
    re = RE / GRID
    slat1, slat2 = SLAT1 * D, SLAT2 * D
    olon, olat = OLON * D, OLAT * D
    sn = math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(sn)
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5)
    sf = math.pow(sf, sn) * math.cos(slat1) / sn
    ro = math.tan(math.pi * 0.25 + olat * 0.5)
    ro = re * sf / math.pow(ro, sn)
    ra = math.tan(math.pi * 0.25 + lat * D * 0.5)
    ra = re * sf / math.pow(ra, sn)
    theta = lon * D - olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= sn
    nx = int(math.floor(ra * math.sin(theta) + XO + 0.5))
    ny = int(math.floor(ro - ra * math.cos(theta) + YO + 0.5))
    return nx, ny
