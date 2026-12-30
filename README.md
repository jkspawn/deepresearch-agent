# 학습 자료 생성 에이전트 팀

LangGraph **오케스트레이터-워커 패턴**을 활용한 프로그래밍 학습 자료 자동 생성기입니다.

## 구조

```
plan → worker(×N) → review → synthesize
```

- **plan**: 코디네이터가 주제를 개념 단위로 분할
- **worker**: 각 개념별로 설명 + 예제 코드 + 퀴즈 생성 (병렬)
- **review**: 예제 코드 실행 검증 + 퀴즈 형식 점검 → 실패 시 재시도
- **synthesize**: 난이도 순서로 최종 학습 자료 조합

## 파일 구성

| 파일 | 설명 |
|------|------|
| `graph.py` | 멀티에이전트 그래프 (plan/worker/review/synthesize) |
| `baseline.py` | 동일 조건 단일 에이전트 비교군 |
| `compare.py` | 팀 vs 단일 에이전트 비교 실행 |
| `app.py` | Streamlit 데모 UI |
| `REPORT.md` | 전체 보고서 (스크린샷 포함) |
| `data/inputs.json` | 테스트 입력 3개 |

## 실행 방법

```bash
# 1. 환경 설정
cp .env.example .env
# .env 파일에 OPENAI_API_KEY 입력

# 2. 패키지 설치
pip install -r requirements.txt

# 3. 에이전트 팀 실행
python graph.py

# 4. 단일 에이전트와 비교
python compare.py

# 5. 데모 UI
streamlit run app.py
```

## 데모 화면

### 기획 — 코디네이터가 주제를 개념별로 분할
![기획](output/screenshot_plan.jpg)

### 워커 실행 타임라인
![타임라인](output/screenshot_timeline.jpg)

### 비교 결과 — 에이전트 팀 vs 단일 에이전트
![비교](output/screenshot_compare.jpg)

## 비교 결과 요약

| 입력 | 팀 시간 | 단일 시간 | 팀 완성도 | 단일 완성도 |
|------|---------|----------|----------|-----------|
| Python 기초 (7개 개념) | 332.4초 | 20.4초 | 100% | 100% |
| pandas 입문 (5개 개념) | 35.8초 | 35.4초 | 100% | 95% |
| print 사용법 (1개 개념) | 21.6초 | 13.4초 | 100% | 100% |

개념 수가 많고 깊이가 필요한 주제에서 팀이 완성도 면에서 유리합니다.

## 기술 스택

- **LangGraph** — 멀티에이전트 오케스트레이션
- **OpenAI gpt-4o-mini** — 코디네이터 + 워커 LLM
- **Streamlit** — 데모 UI
- **Plotly** — 타임라인 시각화
