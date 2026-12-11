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

1. GitHub에서 **비공개(private)** 저장소를 새로 만든다. 예: `bugyeong-weather`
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

`python -m web.build` → `docs/index.html` (예보·주의·지금 관측 지도·부이·성적표·분석 보고서).

- 학습된 모델이 없으면 '앙상블(보정 전)'으로 낸다. 모델이 생기면 자동으로 '보정모델'로 바뀐다.
- 기온은 최근 6시간 AWS 관측과의 오차로 앞 12시간을 바로잡는다 (`기온_관측보정` 열).
- 갱신: `daily`(하루 2번), `obs-hub`(3시간마다, 관측 반영), `train`(주 1회).

GitHub Pages 켜기: 저장소 Settings → Pages → Source: Deploy from a branch → `main` / `/docs`.
무료 계정은 공개 저장소에서만 Pages가 된다. 공개하면 수집 자료도 공개되지만 키는 Secrets라 노출되지 않는다.
