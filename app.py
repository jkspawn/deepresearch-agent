"""
학습 자료 생성 에이전트 팀 — Streamlit 데모
실행: streamlit run app.py
"""

import json
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="학습 자료 에이전트 팀", page_icon="📚", layout="wide")
st.title("📚 학습 자료 생성 에이전트 팀")
st.caption("LangGraph 오케스트레이터-워커 패턴 | plan → worker(×N) → review → synthesize")

OUTPUT_DIR = Path(__file__).parent / "output"

# ── 사이드바 ──────────────────────────────────────

mode = st.sidebar.radio("모드 선택", ["🚀 실시간 실행", "📂 저장된 결과 보기", "📊 비교 결과 보기"])

# ── 공용 표시 함수 ────────────────────────────────

def show_plan(plan: list[dict]):
    st.subheader("📋 코디네이터의 기획 (Plan)")
    for i, task in enumerate(plan):
        st.markdown(
            f"**{task.get('concept_id', i+1)}. {task['title']}** "
            f"(난이도 {task.get('difficulty', '?')}/5)"
        )
        st.markdown(f"> {task.get('instructions', '')}")
        prereqs = task.get("prerequisites", [])
        if prereqs:
            st.markdown(f"  선수 개념: {', '.join(prereqs)}")


def show_worker_results(worker_results: list[dict]):
    st.subheader("👷 워커별 결과")
    for wr in worker_results:
        label = f"{'🔄 재시도 — ' if wr.get('is_retry') else ''}{wr['title']}"
        metrics = wr.get("metrics", {})
        with st.expander(
            f"{label}  |  ⏱ {metrics.get('duration', '?')}초  |  🔧 도구 {metrics.get('tool_calls', '?')}회"
        ):
            m = wr.get("material", {})
            st.markdown(m.get("explanation", "(없음)"))

            code = m.get("example_code", "")
            if code:
                st.code(code, language="python")
                st.text(f"예상 출력: {m.get('expected_output', '')}")

            quiz = m.get("quiz", [])
            if quiz:
                st.markdown("**퀴즈**")
                for j, q in enumerate(quiz):
                    if isinstance(q, dict):
                        st.markdown(f"Q{j+1}. {q.get('question', '')}")
                        for k, opt in enumerate(q.get("options", [])):
                            marker = "✅" if k == q.get("answer_index") else "⬜"
                            st.markdown(f"  {marker} {opt}")
                        st.markdown(f"  _풀이: {q.get('explanation', '')}_")

            tips = m.get("tips", "")
            if tips:
                st.info(f"💡 {tips}")


def show_review(flags: list[dict]):
    st.subheader("🔍 점검 결과 (Review)")
    for f in flags:
        issues = f.get("issues", [])
        icon = "✅" if not issues else ("🔄" if f.get("needs_retry") else "⚠️")
        st.markdown(f"{icon} **{f['title']}**")
        if issues:
            for issue in issues:
                st.markdown(f"  - {issue}")
        else:
            st.markdown("  문제 없음")


def show_final(final: dict):
    st.subheader("📖 최종 학습 자료")
    sections = final.get("sections", [])
    for s in sections:
        st.markdown(f"### {s.get('concept_id', '')}. {s['title']}")
        st.markdown(s.get("explanation", ""))
        code = s.get("example_code", "")
        if code:
            st.code(code, language="python")
        quiz = s.get("quiz", [])
        for j, q in enumerate(quiz):
            if isinstance(q, dict):
                st.markdown(f"**Q{j+1}.** {q.get('question', '')}")
                for k, opt in enumerate(q.get("options", [])):
                    marker = "✅" if k == q.get("answer_index") else "⬜"
                    st.markdown(f"  {marker} {opt}")
        st.divider()


def show_timeline(worker_metrics: list[dict]):
    if not worker_metrics:
        return
    st.subheader("⏱ 워커 실행 타임라인")
    rows = []
    base_time = min(m.get("start_time", 0) for m in worker_metrics)
    for m in worker_metrics:
        rows.append({
            "워커": f"{'🔄 ' if m.get('is_retry') else ''}{m['title']}",
            "시작(초)": round(m.get("start_time", 0) - base_time, 1),
            "끝(초)": round(m.get("end_time", 0) - base_time, 1),
            "소요(초)": m.get("duration", 0),
        })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            y=[row["워커"]],
            x=[row["끝(초)"] - row["시작(초)"]],
            base=[row["시작(초)"]],
            orientation="h",
            text=f'{row["소요(초)"]}초',
            textposition="inside",
            hoverinfo="text",
            hovertext=f'{row["워커"]}: {row["시작(초)"]}~{row["끝(초)"]}초',
        ))
    fig.update_layout(
        showlegend=False,
        xaxis_title="경과 시간 (초)",
        height=max(200, 60 * len(rows)),
        margin=dict(l=20, r=20, t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── 모드 1: 실시간 실행 ───────────────────────────

if mode == "🚀 실시간 실행":
    input_text = st.text_input("주제", "비전공자를 위한 Python 기초 3시간 과정")
    target_audience = st.text_input("대상", "프로그래밍 경험 없는 비전공자")

    if st.button("에이전트 팀 실행", type="primary"):
        with st.spinner("에이전트 팀이 학습 자료를 만들고 있습니다..."):
            from graph import run_team

            result = run_team(input_text, target_audience)

        # 결과 저장
        OUTPUT_DIR.mkdir(exist_ok=True)
        with open(OUTPUT_DIR / "latest_team.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)

        st.success(
            f"완료! {result['team_metrics']['total_concepts']}개 개념, "
            f"{result['team_metrics']['wall_clock_duration']}초 소요"
        )

        tab1, tab2, tab3, tab4 = st.tabs(["기획", "워커 결과", "점검", "최종 자료"])
        with tab1:
            show_plan(result["plan"])
        with tab2:
            show_worker_results(result["worker_results"])
            show_timeline(result["team_metrics"].get("worker_metrics", []))
        with tab3:
            show_review(result["team_metrics"].get("review_flags", []))
        with tab4:
            show_final(result["final_output"])

# ── 모드 2: 저장된 결과 ───────────────────────────

elif mode == "📂 저장된 결과 보기":
    files = sorted(OUTPUT_DIR.glob("compare_*.json")) + sorted(
        OUTPUT_DIR.glob("latest_team.json")
    )
    if not files:
        st.warning("저장된 결과가 없습니다. '실시간 실행' 또는 compare.py를 먼저 실행하세요.")
    else:
        selected = st.sidebar.selectbox("파일 선택", [f.name for f in files])
        with open(OUTPUT_DIR / selected, encoding="utf-8") as f:
            data = json.load(f)

        # compare 결과인 경우
        if "team" in data and "baseline" in data:
            st.subheader(f"입력: {data.get('input', '')}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 에이전트 팀")
                team_metrics = data["team"].get("metrics", {})
                team_eval = data["team"].get("evaluation", {})
                st.metric("소요 시간", f"{team_metrics.get('wall_clock_duration', '?')}초")
                st.metric("코드 실행 성공률", f"{team_eval.get('code_success_rate', 0):.0%}")
                st.metric("퀴즈 정확도", f"{team_eval.get('quiz_format_accuracy', 0):.0%}")
                st.metric("완성도", f"{team_eval.get('content_completeness', 0):.0%}")
            with col2:
                st.markdown("### 단일 에이전트")
                base_metrics = data["baseline"].get("metrics", {})
                base_eval = data["baseline"].get("evaluation", {})
                st.metric("소요 시간", f"{base_metrics.get('wall_clock_duration', '?')}초")
                st.metric("코드 실행 성공률", f"{base_eval.get('code_success_rate', 0):.0%}")
                st.metric("퀴즈 정확도", f"{base_eval.get('quiz_format_accuracy', 0):.0%}")
                st.metric("완성도", f"{base_eval.get('content_completeness', 0):.0%}")

        # team-only 결과인 경우
        elif "plan" in data:
            show_plan(data.get("plan", []))
            show_worker_results(data.get("worker_results", []))
            show_final(data.get("final_output", {}))

# ── 모드 3: 비교 결과 종합 ────────────────────────

elif mode == "📊 비교 결과 보기":
    all_path = OUTPUT_DIR / "all_comparisons.json"
    if not all_path.exists():
        st.warning("비교 결과가 없습니다. `python compare.py`를 먼저 실행하세요.")
    else:
        with open(all_path, encoding="utf-8") as f:
            comparisons = json.load(f)

        st.subheader("전체 비교 요약")

        rows = []
        for c in comparisons:
            te = c["team"].get("evaluation", {})
            be = c["baseline"].get("evaluation", {})
            tm = c["team"].get("metrics", {})
            bm = c["baseline"].get("metrics", {})
            rows.append({
                "입력": c.get("input", ""),
                "팀 시간(초)": tm.get("wall_clock_duration", 0),
                "단일 시간(초)": bm.get("wall_clock_duration", 0),
                "팀 코드성공": te.get("code_success_rate", 0),
                "단일 코드성공": be.get("code_success_rate", 0),
                "팀 퀴즈정확": te.get("quiz_format_accuracy", 0),
                "단일 퀴즈정확": be.get("quiz_format_accuracy", 0),
                "팀 완성도": te.get("content_completeness", 0),
                "단일 완성도": be.get("content_completeness", 0),
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        # 지표별 비교 차트
        metrics_to_plot = ["코드성공", "퀴즈정확", "완성도"]
        for metric in metrics_to_plot:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="에이전트 팀",
                x=df["입력"],
                y=df[f"팀 {metric}"],
            ))
            fig.add_trace(go.Bar(
                name="단일 에이전트",
                x=df["입력"],
                y=df[f"단일 {metric}"],
            ))
            fig.update_layout(
                title=metric,
                barmode="group",
                yaxis_range=[0, 1],
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)
