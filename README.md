# rp-leverage-100t-bond-risk-quant

2006-2026년(21년, 5,471영업일) 장기 패널 데이터와 2,000경로 몬테카를로 시뮬레이션을 통해 **「사모펀드 RP(환매조건부채권) 레버리지 100조 원과 채권시장 잠재 뇌관, 만기 불일치·마진콜 복합 변수 진단 및 포트폴리오 헤지 전략」** 원문의 **18대 핵심 명제(`C01`-`C18`)**를 Python과 R로 전수 교차검증하는 저장소입니다.

## 주요 검증 범위 (18대 명제 전수 감사)
* **만기 불일치 & 캐리 구조 (`C01`-`C03`)**: RP 시장 100조 원 상회, 4배 레버리지(`L=3`) 기대수익률 방정식 및 역캐리(Negative Carry) 전환 취약성
* **금리 충격 & 마진콜 가설 검정 (`C04`-`C06`)**: 자기자본 100억/차입 300억/듀레이션 2.5년 모형에서 `+50bp`(NAV `-5.0%`), `+100bp`(NAV `-10.0%`, 담보유지비율 105% 하회 마진콜), 호가 공백 투매 악순환 및 귀무가설($H_0$) 기각 검증
* **여전채 '한판 떼기' & NBFI 전이 (`C07`-`C09`)**: 1-3년 만기 AA- 및 A+ 등급 여전채 쏠림, 변동성 확대기 수급 역전, MMF 자금 유출 동조화
* **롤오버 경색 & 테일 리스크 (`C10`-`C13`)**: 익일물 20% 현금버퍼 고갈, 연말 북클로징 경색, 정규분포 이탈(초과첨도·CVaR 99%) 및 장외(OTC) 할인 매각 슬리피지 입증
* **퀀트 헤지 시그널 & 21년 백테스트 (`C14`-`C18`)**: 익일물 RP-기준금리 `+15bp` 경보, AA- 스프레드 급등 시 국고채·통안채(Flight to Quality), KOFR·CD 현금성 버퍼의 21년 백테스트 및 Python-R 2,000경로 교차검증

## 실행 방법
```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/rp_cross_validation.R outputs/mc_rp_stress_paths.csv outputs
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/rp_r_summary.txt
pytest -v
