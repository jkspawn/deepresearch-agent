"""
에이전트 팀 vs 단일 에이전트 비교
지표: 코드 실행 성공률, 퀴즈 형식 정확도, 콘텐츠 완성도, 소요 시간
"""

import json
from pathlib import Path

from dotenv import load_dotenv

from graph import run_team, run_python_code
from baseline import run_baseline

load_dotenv()


def evaluate_sections(sections: list[dict]) -> dict:
    """학습 자료 품질 지표 계산"""
    if not sections:
        return {
            "total_concepts": 0,
            "code_success_rate": 0.0,
            "quiz_format_accuracy": 0.0,
            "content_completeness": 0.0,
        }

    # 1. 예제 코드 실행 성공률
    code_results = []
    for s in sections:
        code = s.get("example_code", "").strip()
        if code:
            r = run_python_code(code)
            code_results.append(r["success"])
        else:
            code_results.append(False)
    code_success = sum(code_results) / len(code_results)

    # 2. 퀴즈 형식 정확도: 선택지 4개 + 정답 인덱스 유효
    quiz_valid = quiz_total = 0
    for s in sections:
        for q in s.get("quiz", []):
            if not isinstance(q, dict):
                continue
            quiz_total += 1
            opts = q.get("options", [])
            ans = q.get("answer_index", -1)
            if len(opts) == 4 and 0 <= ans < 4:
                quiz_valid += 1
    quiz_acc = quiz_valid / max(quiz_total, 1)

    # 3. 콘텐츠 완성도 (5개 항목 체크)
    done = checks = 0
    for s in sections:
        checks += 5
        if len(s.get("explanation", "")) >= 50:
            done += 1
        if s.get("example_code", "").strip():
            done += 1
        if s.get("expected_output", "").strip():
            done += 1
        if len(s.get("quiz", [])) >= 2:
            done += 1
        if s.get("tips", "").strip():
            done += 1
    completeness = done / max(checks, 1)

    return {
        "total_concepts": len(sections),
        "code_success_rate": round(code_success, 2),
        "quiz_format_accuracy": round(quiz_acc, 2),
        "content_completeness": round(completeness, 2),
    }


def compare_one(input_text: str, target_audience: str, run_id: str) -> dict:
    """한 입력에 대해 팀 vs 베이스라인 비교"""
    print(f"\n{'=' * 60}")
    print(f"[{run_id}] {input_text}")
    print(f"{'=' * 60}")

    # 에이전트 팀
    print("▶ 에이전트 팀 실행 중...")
    team_result = run_team(input_text, target_audience)
    team_sections = team_result["final_output"].get("sections", [])
    team_eval = evaluate_sections(team_sections)
    team_metrics = team_result["team_metrics"]

    # 베이스라인: 팀이 쓴 도구 호출 수를 예산으로 줌
    budget = max(team_metrics.get("total_tool_calls", 5), 5)
    print(f"▶ 단일 에이전트 실행 중 (도구 호출 예산: {budget}회)...")
    base_result = run_baseline(input_text, target_audience, tool_call_budget=budget)
    base_sections = base_result["result"].get("sections", [])
    base_eval = evaluate_sections(base_sections)
    base_metrics = base_result["metrics"]

    winner = {}
    for metric in ("code_success_rate", "quiz_format_accuracy", "content_completeness"):
        t, b = team_eval[metric], base_eval[metric]
        winner[metric] = "team" if t > b else ("baseline" if b > t else "tie")
    t_time = team_metrics.get("wall_clock_duration", 0)
    b_time = base_metrics.get("wall_clock_duration", 0)
    winner["speed"] = "team" if t_time < b_time else ("baseline" if b_time < t_time else "tie")

    # 콘솔 출력
    print(f"\n{'─' * 60}")
    print(f"{'지표':<20} {'팀':>10} {'단일':>10} {'우승':>8}")
    print(f"{'─' * 60}")
    print(f"{'소요 시간(초)':<20} {t_time:>10.1f} {b_time:>10.1f} {winner['speed']:>8}")
    print(f"{'코드 실행 성공률':<20} {team_eval['code_success_rate']:>10.0%} {base_eval['code_success_rate']:>10.0%} {winner['code_success_rate']:>8}")
    print(f"{'퀴즈 형식 정확도':<20} {team_eval['quiz_format_accuracy']:>10.0%} {base_eval['quiz_format_accuracy']:>10.0%} {winner['quiz_format_accuracy']:>8}")
    print(f"{'콘텐츠 완성도':<20} {team_eval['content_completeness']:>10.0%} {base_eval['content_completeness']:>10.0%} {winner['content_completeness']:>8}")
    print(f"{'─' * 60}")

    return {
        "input": input_text,
        "target_audience": target_audience,
        "run_id": run_id,
        "team": {"metrics": team_metrics, "evaluation": team_eval, "sections": team_sections},
        "baseline": {"metrics": base_metrics, "evaluation": base_eval, "sections": base_sections},
        "winner": winner,
    }


def run_all():
    inputs_path = Path(__file__).parent / "data" / "inputs.json"
    with open(inputs_path, encoding="utf-8") as f:
        data = json.load(f)

    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)

    all_comparisons = []
    for inp in data["inputs"]:
        comp = compare_one(inp["query"], inp["target_audience"], inp["id"])
        all_comparisons.append(comp)
        with open(out / f"compare_{inp['id']}.json", "w", encoding="utf-8") as f:
            json.dump(comp, f, ensure_ascii=False, indent=2, default=str)

    with open(out / "all_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(all_comparisons, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n✅ 비교 완료! {len(all_comparisons)}개 입력 → output/")
    return all_comparisons


if __name__ == "__main__":
    run_all()
