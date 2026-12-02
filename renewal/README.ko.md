# 시드별 재현 결과와 모의 전투 기록

[English](README.md)

이 대시보드는 학습 시드에 따라 승률이 얼마나 달라지는지 보여 줍니다. JSBSim에서 원 논문의 3대3·5대5 MA-SPO 승률은 관측한 시드 범위 안에 들었습니다. 10대10 승률과 팀 크기에 따른 추세는 재현되지 않았습니다. 아래 점 하나가 학습한 지휘관 하나입니다.

![학습 시드별 JSBSim 승률과 팀 크기에 따른 변화](images/seed-results.webp)

| 폴더 | 내용 |
|---|---|
| [dashboard](dashboard/) | 시드별 승률, 시뮬레이터 비교, 3D 리플레이를 담은 pygame 대시보드 15쪽입니다. 실행에 필요한 요약 데이터와 검증 기록이 들어 있습니다. |
| [replays](replays/) | JSBSim에서 기록한 모의 전투 10개, 파일 목록, 미리보기와 오프라인 변환 도구가 있습니다. 개별 사례는 리플레이에서 보고, 전체 승률은 평가 표에서 확인하세요. |
| [blender](blender/) | 전시용 F-16·A-4 모델과 모델 생성 및 기록 궤적 렌더링 스크립트입니다. |
| [data](data/DATA_DICTIONARY.md) | 단위·분모·출처를 정리한 CSV·JSON과 데이터 사전입니다. 원자료 추출 코드는 [data/src](data/src/)에 있습니다. |
| [figures_src](figures_src/) | 한글·영문 도표를 생성하는 Python 코드입니다. 결과 PNG와 PDF는 `renewal/figures/`에 저장됩니다. |

## 대시보드 실행

저장소 최상위 폴더에서 Python 3.12로 실행하세요. 15쪽에서 스페이스바로 리플레이를 멈추거나 재생하고, 시간 막대를 눌러 원하는 시점으로 이동할 수 있습니다.

```sh
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py --page 15
```

![3D 화면에서 다시 본 JSBSim 비행 궤적](images/replay.webp)

## 도표 다시 만들기

영문 도표에 원래 서체를 쓰려면 Times New Roman을 설치하세요. 한글 글꼴과 OFL은 폴더에 포함되어 있습니다. 아래 변환 명령은 발표용 도표의 Pretendard 글꼴을 로컬에서 준비합니다.

```sh
python -m pip install numpy pandas scipy matplotlib pillow fonttools
python renewal/figures_src/otf2ttf.py
python renewal/figures_src/make_all.py --only seeds --lang en,ko --width double
```

`python renewal/figures_src/make_all.py`를 실행하면 등록된 모든 도표를 언어별·폭별로 생성합니다. 동봉한 표에서 데이터 사전과 실험 목록만 재생성하려면 `python renewal/data/src/build_docs.py`를 실행하세요. 표를 처음부터 추출하려면 원 실험 아카이브가 필요합니다. `MASPO_ARCHIVE`를 해당 폴더로 설정하고 `python renewal/data/src/build_data.py`를 실행하세요. 별도 폴더를 `MASPO_DATA_OUT`으로 지정하면 공개 표와 새로 추출한 표를 비교할 수 있습니다.
