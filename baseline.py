"""
단일 에이전트 베이스라인
같은 모델, 도구, 호출 예산으로 학습 자료 전체를 한 에이전트가 생성
"""

import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
try:
    from langchain.agents import create_agent as create_react_agent
except ImportError:
    from langgraph.prebuilt import create_react_agent

from graph import run_python_code, WORKER_MODEL

load_dotenv()

BASELINE_PROMPT = """\
당신은 프로그래밍 교육 콘텐츠 전문가입니다.
주어진 주제와 대상에 맞는 **완전한** 학습 자료를 작성하세요.

규칙:
1. 핵심 개념을 난이도 순서대로 나누어 작성하세요.
2. 각 개념마다 설명, 실행 가능한 순수 Python 예제 코드, 퀴즈 2문제를 포함하세요.
3. verify_python_code 도구로 예제 코드가 동작하는지 테스트하세요.
4. 외부 패키지 없이 순수 Python만 사용하세요.
5. 대상 수준에 맞게 쉽게 작성하세요.

최종 답변은 반드시 아래 JSON 형식으로만 작성하세요 (다른 텍스트 없이 JSON만):
```json
{{
    "title": "전체 제목",
    "sections": [
        {{
            "title": "개념 제목",
            "explanation": "개념 설명",
            "example_code": "실행 가능한 Python 예제 코드",
            "expected_output": "예상 출력",
            "quiz": [
                {{
                    "question": "문제",
                    "options": ["A", "B", "C", "D"],
                    "answer_index": 0,
                    "explanation": "풀이"
                }}
            ],
            "tips": "학습 팁"
        }}
    ]
}}
```"""


def run_baseline(
    input_text: str, target_audience: str, tool_call_budget: int = 15
) -> dict:
    call_count = {"n": 0}

    @tool
    def verify_python_code(code: str) -> str:
        """Python 코드를 실행하고 결과를 반환합니다."""
        if call_count["n"] >= tool_call_budget:
            return f"도구 호출 한도({tool_call_budget}회)를 초과했습니다."
        call_count["n"] += 1
        result = run_python_code(code)
        if result["success"]:
            return f"실행 성공!\n출력:\n{result['stdout']}"
        return f"실행 실패!\n에러:\n{result['stderr']}"

    llm = ChatOpenAI(model=WORKER_MODEL, temperature=0.3)
    agent = create_react_agent(llm, [verify_python_code])

    start = time.time()
    result = agent.invoke({
        "messages": [
            SystemMessage(content=BASELINE_PROMPT),
            HumanMessage(content=f"주제: {input_text}\n대상: {target_audience}"),
        ]
    })
    duration = time.time() - start

    final_msg = result["messages"][-1].content
    parsed = _parse_baseline(final_msg, input_text)

    return {
        "result": parsed,
        "metrics": {
            "wall_clock_duration": round(duration, 2),
            "tool_calls": call_count["n"],
            "messages_count": len(result["messages"]),
        },
    }


def _parse_baseline(text: str, default_title: str) -> dict:
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    return {
        "title": default_title,
        "sections": [
            {
                "title": "전체",
                "explanation": text,
                "example_code": "",
                "expected_output": "",
                "quiz": [],
                "tips": "",
            }
        ],
    }


if __name__ == "__main__":
    result = run_baseline(
        "비전공자를 위한 Python 기초 3시간 과정",
        "프로그래밍 경험 없는 비전공자",
    )
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "baseline_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"완료! 소요 시간: {result['metrics']['wall_clock_duration']}초")
