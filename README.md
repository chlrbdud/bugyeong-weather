# 부울경 예보 보정 프로젝트 — 1단계: 수집기

부산(159)·울산(152)·창원(155) ASOS 지점을 대상으로 아래 세 가지를 매일 쌓는다.

| 자료 | 출처 | 저장 위치 | 주기 |
|---|---|---|---|
| 기상청 단기예보 (05시·17시 발표분) | 공공데이터포털 | `data/kma_forecast/` | 하루 2회 |
| 해외 모델 예보 (ECMWF·GFS·JMA·ICON) | Open-Meteo | `data/openmeteo_snapshot/` | 하루 2회 |
| 실제 관측 (정답값) | 공공데이터포털 ASOS | `data/asos/<지점>/<연-월>.csv` | 하루 2회 (최근 3일 갱신) |

과거 자료는 `backfill` 워크플로로 한 번에 채운다.
- ASOS: 2021-01부터
- 해외 모델의 '1일 전·2일 전 예보': 2024-01부터 (Open-Meteo Previous Runs API)

## 설정 (한 번만)

1. GitHub에서 **공개(public)** 저장소를 새로 만든다 (아래 '예보 웹페이지' 참고). 예: `bugyeong-weather`
2. 이 폴더 내용을 그대로 올린다. `.github` 폴더도 꼭 포함해야 한다.
3. 저장소 **Settings → Secrets and variables → Actions → New repository secret**
   - Name: `KMA_SERVICE_KEY`
   - Secret: 공공데이터포털 **일반 인증키(Decoding)**
4. **Actions** 탭에서 워크플로를 활성화한다.
5. `daily-collect` → **Run workflow**로 한 번 수동 실행한다. 초록불이 뜨는지, `data/`에 파일이 생기는지 확인한다.
6. `backfill` → **Run workflow**를 한 번 실행한다. 몇 분에서 수십 분 걸린다.

## 로컬에서 실행할 때

```bash
pip install -r requirements.txt
set KMA_SERVICE_KEY=발급받은_Decoding_키      # Windows (PowerShell은 $env:KMA_SERVICE_KEY="...")
python -m collectors.kma_forecast
python -m collectors.openmeteo snapshot
python -m collectors.asos
```

## 알려진 리스크

- GitHub Actions 서버는 해외에 있다. 공공데이터포털이 해외 IP를 막으면 기상청 단계만 실패한다(다른 단계는 계속 진행). 그때는 Windows 작업 스케줄러로 로컬에서 돌리는 방식으로 바꾼다.
- GitHub 예약 실행은 수십 분 늦어질 수 있다. 05시 발표분을 받는 데는 문제가 없다.
- Open-Meteo는 비상업 용도로만 무료다.

## 검증

```
python -m verify.baseline                 # reports/latest.md 생성
python -m verify.baseline --since 2025-06-01
python -m pytest -q tests                 # 가짜 자료로 파이프라인 점검
```

매일 수집과 백필이 끝나면 자동으로 돌아서 `reports/`에 커밋된다. 무엇을 왜 재는지는 `ROADMAP.md`를 볼 것.

## 보정 모델 (2단계)

```
python -m model.train            # 학습 + reports/model_latest.md
python -m model.predict          # 최신 수집분으로 forecasts/latest.md
python -m verify.revisions       # 기상청 예보 수정 속도 → reports/revisions_latest.md
python -m pytest -q              # 가짜 자료로 전체 흐름 테스트
```

워크플로: `daily`(수집·검증·예측), `kma-extra`(기상청 나머지 6회), `train`(주 1회 재학습), `backfill`, `backfill-extra`.

## 관측 확장

```
python -m collectors.kma_hub probe     # API허브 응답 확인 (KMA_APIHUB_KEY 필요)
python -m collectors.kma_hub recent    # 부울경 AWS + 해양기상부이 최근 6시간
python -m collectors.tide              # 조석 고·저조 3일
python -m verify.spatial               # ASOS 3지점이 놓친 호우 → reports/spatial_latest.md
```

워크플로: `obs-hub`(3시간마다), `backfill-hub`(수동, 이어받기), `probe`(수동, 응답 확인).

## 예보 웹페이지

`python -m web.build --out _site` → `_site/index.html` + `radar.png` (예보·주의·레이더/AWS 지도·부이·성적표·분석 보고서).

- 학습된 모델이 없으면 '앙상블(보정 전)'으로 낸다. 모델이 생기면 자동으로 '보정모델'로 바뀐다.
- 기온은 최근 6시간 AWS 관측과의 오차로 앞 12시간을 바로잡는다 (`기온_관측보정` 열).
- 웹페이지는 `nowcast` 워크플로가 20분마다, 그리고 다른 수집 워크플로가 끝날 때마다 GitHub Pages로 바로 올린다. 저장소에는 커밋하지 않는다.

GitHub Pages 켜기: Settings → Pages → Source: **GitHub Actions**.
페이지 주소를 알림에 붙이려면 Settings → Secrets and variables → Actions → **Variables** 탭에 `SITE_URL` 추가.

**저장소는 공개(public)로 둘 것.** 20분 주기 실행은 한 달 3천 분 안팎이라 비공개 무료 한도(2천 분)를 넘는다. 공개 저장소는 Actions·Pages가 무료다. 수집 자료는 공개되지만 키는 Secrets라 노출되지 않는다.

## 강수 초단기 (앞 3시간)

1. **레이더 외삽** (`collectors/radar.py`): API허브 HSR 레이더 합성(5분, 500m)을 받아 부울경 주변을 2km로 줄이고, 20분 전 장면과 맞대 비구름 이동 방향·속도를 구한 뒤 그대로 밀어 지점별 앞 3시간 강수와 P(≥1)·P(≥10)을 낸다. 반사도→강우는 Z=200R^1.6.
2. **AWS 지속성** (`model/nowcast.py`): 레이더가 없거나 40분보다 오래됐으면 관측소의 지난 1시간 강수를 앞 시간에 섞는다.
3. 섞는 비율은 exp(−시간/τ). AWS는 τ를 학습 때 자동으로 맞추고(`reports/nowcast_latest.md`), 레이더는 τ=2시간 기본값(아직 미조정). 표에서 📡=레이더 반영, 👁=관측 반영.

한계: 비구름이 새로 생기거나 사라지는 건 못 잡는다(여름 대류성 소나기에 약함). 전체 비구름을 한 속도로만 민다. Z-R 변환은 강우 종류에 따라 오차가 크다. 레이더 API 주소·파라미터는 문서로 확인 못 해서 `probe`로 먼저 확인해야 한다.

## 텔레그램 알림 (`alerts/telegram.py`)

보내는 것: 폭우 가능성 구간(P≥10mm/h ≥ 50%), 강한 비+만조 겹침, 레이더상 3시간 안 강한 비구름 접근, 부울경 AWS 어디든 1시간 30mm 이상 실측. 같은 알림은 6시간 안에 다시 보내지 않는다.

설정:
1. 텔레그램에서 `@BotFather` → `/newbot` → 받은 토큰을 Secret `TELEGRAM_BOT_TOKEN`으로 저장 (대화창에 붙이지 말 것).
2. 만든 봇에게 아무 메시지나 보낸 뒤 브라우저로 `https://api.telegram.org/bot<토큰>/getUpdates` 를 열어 `"chat":{"id":숫자` 를 찾아 Secret `TELEGRAM_CHAT_ID`로 저장.
3. `probe` 워크플로를 돌리면 연결 확인 메시지가 한 통 온다.
