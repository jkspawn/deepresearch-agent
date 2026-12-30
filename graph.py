"""
학습 자료 생성 에이전트 팀
LangGraph 오케스트레이터-워커 패턴: plan → worker(×N) → review → synthesize
"""

import operator
import os
import sys
import json
import time
import re
import subprocess
import tempfile
from typing import Annotated, TypedDict
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
try:
    from langchain.agents import create_agent as create_react_agent
except ImportError:
    from langgraph.prebuilt import create_react_agent

load_dotenv()

# ───────────────────────────────────────────────────
# 구조화 출력 모델
# ───────────────────────────────────────────────────

class ConceptTask(BaseModel):
    concept_id: int = Field(description="개념 순서 번호 (1부터)")
    title: str = Field(description="개념 제목")
    instructions: str = Field(description="워커에게 줄 구체적 지시")
    difficulty: int = Field(description="난이도 1~5")
    prerequisites: list[str] = Field(default_factory=list, description="선수 개념 제목")


class PlanOutput(BaseModel):
    concepts: list[ConceptTask]
    total_duration_minutes: int = Field(description="전체 예상 학습 시간(분)")


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(description="4개 선택지")
    answer_index: int = Field(description="정답 인덱스 0~3")
    explanation: str


class ConceptMaterial(BaseModel):
    title: str
    explanation: str
    example_code: str
    expected_output: str
    quiz: list[QuizQuestion]
    tips: str


# ───────────────────────────────────────────────────
# State
# ───────────────────────────────────────────────────

class OverallState(TypedDict):
    input: str
    target_audience: str
    plan: list[dict]
    worker_results: Annotated[list[dict], operator.add]
    review_flags: list[dict]
    retry_count: int
    final_output: dict
    team_metrics: dict


class WorkerState(TypedDict):
    task: dict
    all_titles: list[str]
    target_audience: str
    is_retry: bool
    feedback: str


# ───────────────────────────────────────────────────
# 코드 실행 유틸리티
# ───────────────────────────────────────────────────

def run_python_code(code: str, timeout: int = 10) -> dict:
    """Python 코드를 안전하게 실행"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            temp_path = f.name

        result = subprocess.run(
            [sys.executable, "-I", temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout[:2000],
            "stderr": result.stderr[:2000],
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "stdout": "", "stderr": "실행 시간 초과 (10초)"}
    except Exception as e:
        return {"success": False, "stdout": "", "stderr": str(e)}
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


# ───────────────────────────────────────────────────
# 모델 설정
# ───────────────────────────────────────────────────

COORDINATOR_MODEL = os.getenv("COORDINATOR_MODEL", "gpt-4o-mini")
WORKER_MODEL = os.getenv("WORKER_MODEL", "gpt-4o-mini")


def get_coordinator_llm():
    return ChatOpenAI(model=COORDINATOR_MODEL, temperature=0)


def get_worker_llm():
    return ChatOpenAI(model=WORKER_MODEL, temperature=0.3)


# ───────────────────────────────────────────────────
# Plan 노드 — 코디네이터가 주제를 개념별 과제로 나눔
# ───────────────────────────────────────────────────

PLAN_PROMPT = """\
당신은 프로그래밍 교육 과정 설계 전문가입니다.
주어진 주제와 대상을 분석해서 학습해야 할 핵심 개념들을 순서대로 나누세요.

규칙:
- 각 개념은 독립적으로 학습 가능해야 합니다.
- 난이도 순서대로 배치하세요 (쉬운 것 → 어려운 것).
- 각 개념에는 워커가 학습 자료를 쓸 수 있도록 구체적인 지시를 포함하세요.
- 최소 1개, 최대 7개 개념으로 나누세요.
- 주제가 아주 단순하면 1개로도 충분합니다.
- 선수 개념이 있다면 명시하세요."""


def plan_node(state: OverallState) -> dict:
    llm = get_coordinator_llm()
    structured_llm = llm.with_structured_output(PlanOutput)

    start = time.time()
    result = structured_llm.invoke([
        SystemMessage(content=PLAN_PROMPT),
        HumanMessage(content=f"주제: {state['input']}\n대상: {state['target_audience']}"),
    ])
    duration = time.time() - start

    plan = [c.model_dump() for c in result.concepts]
    return {
        "plan": plan,
        "team_metrics": {
            "plan_duration": round(duration, 2),
            "total_concepts": len(plan),
        },
    }


# ───────────────────────────────────────────────────
# Worker 노드 — 개별 개념 학습 자료 생성
# ───────────────────────────────────────────────────

WORKER_PROMPT = """\
당신은 프로그래밍 교육 콘텐츠 작성자입니다.
주어진 개념에 대해 학습 자료를 만드세요.

규칙:
1. 설명은 대상 수준에 맞게 쉽게 작성하세요.
2. 예제 코드는 반드시 실행 가능한 순수 Python 코드여야 합니다 (외부 패키지 사용 금지).
3. verify_python_code 도구를 사용해서 예제 코드가 실제로 동작하는지 꼭 확인하세요.
4. 퀴즈는 2문제, 각 4개 선택지, 정답 인덱스와 풀이를 포함하세요.
5. 다른 워커가 담당하는 개념과 내용이 겹치지 않게 하세요.

다른 워커가 담당하는 개념: {other_titles}
대상 수준: {target_audience}

최종 답변은 반드시 아래 JSON 형식으로만 작성하세요 (다른 텍스트 없이 JSON만):
```json
{{
    "title": "개념 제목",
    "explanation": "개념 설명 (마크다운)",
    "example_code": "실행 가능한 Python 예제 코드",
    "expected_output": "예제 코드의 예상 출력 결과",
    "quiz": [
        {{
            "question": "문제 텍스트",
            "options": ["선택지1", "선택지2", "선택지3", "선택지4"],
            "answer_index": 0,
            "explanation": "정답 풀이"
        }}
    ],
    "tips": "학습 팁이나 주의사항"
}}
```"""

MAX_TOOL_CALLS_PER_WORKER = 3


def worker_node(state: dict) -> dict:
    task = state["task"]
    all_titles = state.get("all_titles", [])
    target_audience = state.get("target_audience", "")
    is_retry = state.get("is_retry", False)
    feedback = state.get("feedback", "")

    call_count = {"n": 0}

    @tool
    def verify_python_code(code: str) -> str:
        """Python 코드를 실행해서 결과를 확인합니다. 예제 코드가 올바른지 테스트하세요."""
        if call_count["n"] >= MAX_TOOL_CALLS_PER_WORKER:
            return f"도구 호출 한도({MAX_TOOL_CALLS_PER_WORKER}회)를 초과했습니다."
        call_count["n"] += 1
        result = run_python_code(code)
        if result["success"]:
            return f"실행 성공!\n출력:\n{result['stdout']}"
        return f"실행 실패!\n에러:\n{result['stderr']}"

    worker_llm = get_worker_llm()
    agent = create_react_agent(worker_llm, [verify_python_code])

    other_titles = [t for t in all_titles if t != task["title"]]
    prompt = WORKER_PROMPT.format(
        other_titles=", ".join(other_titles) if other_titles else "없음",
        target_audience=target_audience,
    )

    user_msg = f"개념: {task['title']}\n지시: {task['instructions']}\n난이도: {task['difficulty']}/5"
    if is_retry and feedback:
        user_msg += f"\n\n⚠️ 이전 결과에 문제가 있어 다시 작성합니다. 피드백:\n{feedback}"

    start = time.time()
    start_ts = start  # 타임라인용 절대 시각

    try:
        result = agent.invoke({
            "messages": [
                SystemMessage(content=prompt),
                HumanMessage(content=user_msg),
            ]
        })
        duration = time.time() - start
        final_msg = result["messages"][-1].content
        material = _parse_material(final_msg, task["title"])
        total_messages = len(result["messages"])
    except Exception as e:
        duration = time.time() - start
        material = {
            "title": task["title"],
            "explanation": f"생성 중 오류: {e}",
            "example_code": "",
            "expected_output": "",
            "quiz": [],
            "tips": "",
        }
        total_messages = 0

    return {
        "worker_results": [
            {
                "concept_id": task["concept_id"],
                "title": task["title"],
                "material": material,
                "is_retry": is_retry,
                "metrics": {
                    "duration": round(duration, 2),
                    "tool_calls": call_count["n"],
                    "messages_count": total_messages,
                    "start_time": round(start_ts, 3),
                    "end_time": round(start_ts + duration, 3),
                },
            }
        ]
    }


def _parse_material(text: str, default_title: str) -> dict:
    """LLM 응답에서 JSON 학습 자료 파싱"""
    # ```json ... ``` 블록
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # 가장 바깥 { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    return {
        "title": default_title,
        "explanation": text,
        "example_code": "",
        "expected_output": "",
        "quiz": [],
        "tips": "",
    }


# ───────────────────────────────────────────────────
# Review 노드 — 워커 결과 검증
# ───────────────────────────────────────────────────

MAX_RETRIES = 1


def review_node(state: OverallState) -> dict:
    results = state["worker_results"]
    retry_count = state.get("retry_count", 0)
    plan = state["plan"]

    # 개념별 최신 결과만 추출
    latest: dict[int, dict] = {}
    for r in results:
        cid = r["concept_id"]
        if cid not in latest or r.get("is_retry", False):
            latest[cid] = r

    flags = []
    for cid, result in sorted(latest.items()):
        material = result["material"]
        issues: list[str] = []

        # 1) 예제 코드 실행 검증
        code = material.get("example_code", "").strip()
        if code:
            code_result = run_python_code(code)
            if not code_result["success"]:
                issues.append(f"예제 코드 실행 실패: {code_result['stderr'][:200]}")
        else:
            issues.append("예제 코드가 없습니다")

        # 2) 퀴즈 형식 검증
        quiz = material.get("quiz", [])
        if len(quiz) < 2:
            issues.append(f"퀴즈 {len(quiz)}개 (최소 2개 필요)")
        for i, q in enumerate(quiz):
            if isinstance(q, dict):
                opts = q.get("options", [])
                ans = q.get("answer_index", -1)
                if len(opts) != 4:
                    issues.append(f"퀴즈 {i+1}: 선택지 {len(opts)}개 (4개 필요)")
                if not (0 <= ans < max(len(opts), 1)):
                    issues.append(f"퀴즈 {i+1}: 정답 인덱스 범위 초과")

        # 3) 설명 길이 검증
        explanation = material.get("explanation", "")
        if len(explanation) < 50:
            issues.append("설명이 너무 짧습니다 (50자 미만)")

        matching_task = next((t for t in plan if t["concept_id"] == cid), None)
        needs_retry = bool(issues) and retry_count < MAX_RETRIES

        flags.append({
            "concept_id": cid,
            "title": result["title"],
            "issues": issues,
            "needs_retry": needs_retry,
            "retry_task": matching_task if needs_retry else None,
            "feedback": "; ".join(issues) if needs_retry else "",
        })

    return {"review_flags": flags, "retry_count": retry_count + 1}


# ───────────────────────────────────────────────────
# Synthesize 노드 — 최종 학습 자료 조합
# ───────────────────────────────────────────────────

def synthesize_node(state: OverallState) -> dict:
    results = state["worker_results"]

    # 개념별 최신 결과
    latest: dict[int, dict] = {}
    for r in results:
        cid = r["concept_id"]
        if cid not in latest or r.get("is_retry", False):
            latest[cid] = r

    ordered = [latest[cid] for cid in sorted(latest.keys())]

    sections = []
    for item in ordered:
        m = item["material"]
        sections.append({
            "concept_id": item["concept_id"],
            "title": m.get("title", item["title"]),
            "explanation": m.get("explanation", ""),
            "example_code": m.get("example_code", ""),
            "expected_output": m.get("expected_output", ""),
            "quiz": m.get("quiz", []),
            "tips": m.get("tips", ""),
        })

    worker_metrics = []
    for r in results:
        worker_metrics.append({
            "concept_id": r["concept_id"],
            "title": r["title"],
            "is_retry": r.get("is_retry", False),
            **r["metrics"],
        })

    team_metrics = dict(state.get("team_metrics", {}))
    team_metrics["worker_metrics"] = worker_metrics
    team_metrics["total_tool_calls"] = sum(m["tool_calls"] for m in worker_metrics)
    team_metrics["review_flags"] = state.get("review_flags", [])

    final = {
        "title": state["input"],
        "target_audience": state["target_audience"],
        "sections": sections,
        "total_concepts": len(sections),
    }

    return {"final_output": final, "team_metrics": team_metrics}


# ───────────────────────────────────────────────────
# 라우팅
# ───────────────────────────────────────────────────

def route_to_workers(state: OverallState):
    plan = state["plan"]
    all_titles = [t["title"] for t in plan]
    return [
        Send(
            "worker",
            {
                "task": task,
                "all_titles": all_titles,
                "target_audience": state.get("target_audience", ""),
                "is_retry": False,
                "feedback": "",
            },
        )
        for task in plan
    ]


def route_after_review(state: OverallState):
    flags = state.get("review_flags", [])
    retry_needed = [f for f in flags if f.get("needs_retry")]
    if retry_needed:
        all_titles = [t["title"] for t in state["plan"]]
        return [
            Send(
                "worker",
                {
                    "task": f["retry_task"],
                    "all_titles": all_titles,
                    "target_audience": state.get("target_audience", ""),
                    "is_retry": True,
                    "feedback": f["feedback"],
                },
            )
            for f in retry_needed
        ]
    return "synthesize"


# ───────────────────────────────────────────────────
# 그래프 빌드
# ───────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(OverallState)

    builder.add_node("plan", plan_node)
    builder.add_node("worker", worker_node)
    builder.add_node("review", review_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", route_to_workers, ["worker"])
    builder.add_edge("worker", "review")
    builder.add_conditional_edges(
        "review", route_after_review, ["worker", "synthesize"]
    )
    builder.add_edge("synthesize", END)

    return builder.compile()


# ───────────────────────────────────────────────────
# 실행 함수
# ───────────────────────────────────────────────────

def run_team(input_text: str, target_audience: str) -> dict:
    graph = build_graph()
    start = time.time()

    result = graph.invoke({
        "input": input_text,
        "target_audience": target_audience,
        "plan": [],
        "worker_results": [],
        "review_flags": [],
        "retry_count": 0,
        "final_output": {},
        "team_metrics": {},
    })

    total = time.time() - start
    result["team_metrics"]["wall_clock_duration"] = round(total, 2)
    return result


if __name__ == "__main__":
    result = run_team(
        "비전공자를 위한 Python 기초 3시간 과정",
        "프로그래밍 경험 없는 비전공자",
    )
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "team_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    metrics = result["team_metrics"]
    print(f"완료! {metrics['total_concepts']}개 개념 생성")
    print(f"총 소요 시간: {metrics['wall_clock_duration']}초")
