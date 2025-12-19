"""
[실습] 실전 에이전트 구축: 금리동향 자동분석
===============================================
6-2 다중스텝 추론 + 6-3 멀티에이전트 패턴 통합!

▶ 6-2에서 배운 것: 다중 스텝 추론 (여러 Tool 순차 호출)
▶ 6-3에서 배운 것: 멀티 에이전트 (Supervisor 패턴)
▶ 6-4에서 통합: 여러 에이전트가 각자 다중 스텝으로 협업!

[아키텍처]
- Supervisor: 작업 분배 및 조율
- Search Agent: 금리 검색 → 국가별 비교 → 뉴스 확인 (다중 스텝)
- Analysis Agent: 영향 분석 → 전략 수립 → 리스크 체크 (다중 스텝)

실행 방법:
    streamlit run lecture6-4_interest_rate_agent.py

필요 패키지:
    pip install streamlit langchain langchain-openai langgraph python-dotenv tavily-python
"""

import os
import json
import operator
import warnings
from datetime import datetime
from typing import TypedDict, Annotated, Literal, List

# LangGraph 버전 호환성 경고 숨김
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langgraph")

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

load_dotenv()


# =============================================================================
# 1. 상태 정의 (6-3에서 배운 패턴)
# =============================================================================

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # 메시지 누적
    next: str  # 다음 에이전트
    results: dict  # 각 에이전트 결과 저장
    steps: list  # 실행된 스텝 추적 (다중 스텝 시각화용)


# =============================================================================
# 2. Tool 정의 - 다중 스텝 추론을 위한 연계 Tool들
# =============================================================================

# ===== Search Agent Tools (3개 - 순차 호출 가능) =====

@tool
def search_interest_rate(
    query: Annotated[str, "검색할 금리 쿼리 (예: '한국 기준금리', 'Fed 금리')"]
) -> str:
    """[Step 1] 웹에서 최신 금리 정보를 검색합니다.

    다중 스텝의 첫 번째 단계로 사용됩니다.
    이 결과를 바탕으로 compare_rates나 search_rate_news를 호출할 수 있습니다.
    """
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(
        query=f"{query} 2025",
        search_depth="basic",
        max_results=5,
        include_answer=True
    )

    return json.dumps({
        "step": "금리 검색",
        "query": query,
        "answer": response.get("answer", ""),
        "sources": [{"title": r.get("title"), "url": r.get("url")}
                   for r in response.get("results", [])[:3]],
        "next_step_hint": "compare_rates로 다른 국가와 비교하거나, search_rate_news로 관련 뉴스를 검색할 수 있습니다."
    }, ensure_ascii=False, indent=2)


@tool
def compare_rates(
    countries: Annotated[str, "비교할 국가들 (예: '한국, 미국, 일본')"]
) -> str:
    """[Step 2] 여러 국가의 금리를 비교 검색합니다.

    search_interest_rate 이후 다중 스텝의 두 번째로 호출됩니다.
    국가 간 금리 차이와 스프레드를 분석합니다.
    """
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(
        query=f"{countries} 기준금리 비교 스프레드 2025",
        search_depth="basic",
        max_results=5,
        include_answer=True
    )

    return json.dumps({
        "step": "국가별 금리 비교",
        "countries": countries,
        "comparison": response.get("answer", ""),
        "sources": [{"title": r.get("title"), "url": r.get("url")}
                   for r in response.get("results", [])[:3]]
    }, ensure_ascii=False, indent=2)


@tool
def search_rate_news(
    topic: Annotated[str, "검색할 금리 관련 뉴스 주제 (예: '금리 인하 전망', 'FOMC 결정')"]
) -> str:
    """[Step 3] 금리 관련 최신 뉴스를 검색합니다.

    금리 검색/비교 후 최신 동향과 전망을 파악할 때 사용합니다.
    """
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(
        query=f"{topic} 뉴스 전망 2025",
        search_depth="basic",
        max_results=5,
        include_answer=True
    )

    return json.dumps({
        "step": "금리 뉴스 검색",
        "topic": topic,
        "news_summary": response.get("answer", ""),
        "articles": [{"title": r.get("title"), "url": r.get("url")}
                    for r in response.get("results", [])[:3]]
    }, ensure_ascii=False, indent=2)


# ===== Analysis Agent Tools (3개 - 순차 호출 가능) =====

# 투자 영향 데이터베이스
IMPACT_DB = {
    "인상": {
        "주식": {"영향": "부정적", "이유": "할인율 상승으로 주가 하락 압력", "전략": "가치주·방어주 비중 확대"},
        "채권": {"영향": "부정적", "이유": "기존 채권 가격 하락", "전략": "단기채로 듀레이션 축소"},
        "예금": {"영향": "긍정적", "이유": "예금 금리 상승", "전략": "고금리 예금 상품 가입"},
        "부동산": {"영향": "부정적", "이유": "대출 이자 부담 증가", "전략": "신규 투자 보류, 현금 확보"}
    },
    "인하": {
        "주식": {"영향": "긍정적", "이유": "할인율 하락으로 주가 상승 기대", "전략": "성장주 비중 확대"},
        "채권": {"영향": "긍정적", "이유": "기존 채권 가격 상승", "전략": "장기채 비중 확대"},
        "예금": {"영향": "부정적", "이유": "예금 금리 하락", "전략": "다른 투자 자산으로 분산"},
        "부동산": {"영향": "긍정적", "이유": "대출 이자 부담 감소", "전략": "투자 기회 모색"}
    },
    "동결": {
        "주식": {"영향": "중립", "이유": "금리 외 다른 요인이 더 중요", "전략": "기업 실적 중심 투자"},
        "채권": {"영향": "중립", "이유": "현 수준 유지", "전략": "현 포트폴리오 유지"},
        "예금": {"영향": "중립", "이유": "현 금리 유지", "전략": "만기 시 재검토"},
        "부동산": {"영향": "중립", "이유": "현 조건 유지", "전략": "장기 관점 검토"}
    }
}


@tool
def analyze_impact(
    direction: Annotated[str, "금리 방향 (인상/인하/동결)"],
    asset: Annotated[str, "자산 유형 (주식/채권/예금/부동산)"]
) -> str:
    """[Step 1] 금리 변동이 특정 자산에 미치는 영향을 분석합니다.

    다중 스텝의 첫 번째로, 기본 영향을 분석합니다.
    이후 get_strategy나 assess_risk를 호출할 수 있습니다.
    """
    if direction not in IMPACT_DB or asset not in IMPACT_DB[direction]:
        return json.dumps({"error": "유효하지 않은 입력"}, ensure_ascii=False)

    result = IMPACT_DB[direction][asset]
    return json.dumps({
        "step": "영향 분석",
        "금리방향": direction,
        "자산": asset,
        **result,
        "next_step_hint": "get_strategy로 상세 전략을 확인하거나, assess_risk로 리스크를 평가할 수 있습니다."
    }, ensure_ascii=False, indent=2)


@tool
def get_strategy(
    direction: Annotated[str, "금리 방향 (인상/인하/동결)"],
    investor_type: Annotated[str, "투자자 유형 (공격형/중립형/안정형)"]
) -> str:
    """[Step 2] 투자자 유형에 맞는 상세 전략을 제공합니다.

    analyze_impact 이후 투자자 성향에 맞는 구체적 전략을 수립합니다.
    """
    strategies = {
        "인상": {
            "공격형": {"추천비중": "주식 40%, 채권 30%, 현금 30%", "핵심전략": "가치주 저점 매수, 단기채 중심"},
            "중립형": {"추천비중": "주식 30%, 채권 40%, 현금 30%", "핵심전략": "배당주 유지, 채권 듀레이션 축소"},
            "안정형": {"추천비중": "주식 10%, 채권 40%, 예금 50%", "핵심전략": "고금리 예금 활용, 원금보장 상품"}
        },
        "인하": {
            "공격형": {"추천비중": "주식 70%, 채권 20%, 현금 10%", "핵심전략": "성장주 적극 매수, 레버리지 활용"},
            "중립형": {"추천비중": "주식 50%, 채권 30%, 현금 20%", "핵심전략": "우량주 중심, 장기채 비중 확대"},
            "안정형": {"추천비중": "주식 20%, 채권 50%, 예금 30%", "핵심전략": "채권펀드 중심, 배당주 일부"}
        },
        "동결": {
            "공격형": {"추천비중": "주식 60%, 채권 25%, 현금 15%", "핵심전략": "실적 호전 종목 발굴"},
            "중립형": {"추천비중": "주식 40%, 채권 35%, 현금 25%", "핵심전략": "현 포트폴리오 유지, 리밸런싱"},
            "안정형": {"추천비중": "주식 15%, 채권 45%, 예금 40%", "핵심전략": "변동성 관리, 안정적 이자수익"}
        }
    }

    if direction not in strategies or investor_type not in strategies[direction]:
        return json.dumps({"error": "유효하지 않은 입력"}, ensure_ascii=False)

    result = strategies[direction][investor_type]
    return json.dumps({
        "step": "전략 수립",
        "금리방향": direction,
        "투자자유형": investor_type,
        **result
    }, ensure_ascii=False, indent=2)


@tool
def assess_risk(
    direction: Annotated[str, "금리 방향 (인상/인하/동결)"],
    asset: Annotated[str, "자산 유형 (주식/채권/예금/부동산)"]
) -> str:
    """[Step 3] 금리 변동에 따른 투자 리스크를 평가합니다.

    영향 분석, 전략 수립 후 최종적으로 리스크를 점검합니다.
    """
    risks = {
        "인상": {
            "주식": {"리스크등급": "높음", "주요위험": "밸류에이션 하락, 성장주 타격", "대응방안": "손절라인 설정, 분할매수"},
            "채권": {"리스크등급": "중간", "주요위험": "평가손실, 장기채 손실 확대", "대응방안": "만기보유 전략, 단기채 전환"},
            "예금": {"리스크등급": "매우낮음", "주요위험": "인플레이션 리스크", "대응방안": "실질금리 확인"},
            "부동산": {"리스크등급": "높음", "주요위험": "가격하락, 거래절벽", "대응방안": "레버리지 축소, 현금흐름 확보"}
        },
        "인하": {
            "주식": {"리스크등급": "중간", "주요위험": "버블 우려, 조정 가능성", "대응방안": "분할매수, 이익실현 병행"},
            "채권": {"리스크등급": "낮음", "주요위험": "금리 반등시 손실", "대응방안": "듀레이션 관리"},
            "예금": {"리스크등급": "낮음", "주요위험": "실질 수익률 하락", "대응방안": "투자자산 분산"},
            "부동산": {"리스크등급": "중간", "주요위험": "과열 우려", "대응방안": "적정가격 분석"}
        },
        "동결": {
            "주식": {"리스크등급": "중간", "주요위험": "개별종목 리스크", "대응방안": "종목 선별 강화"},
            "채권": {"리스크등급": "낮음", "주요위험": "금리 방향성 불확실", "대응방안": "분산투자"},
            "예금": {"리스크등급": "매우낮음", "주요위험": "기회비용", "대응방안": "일부 투자자산 편입 고려"},
            "부동산": {"리스크등급": "중간", "주요위험": "지역별 차별화", "대응방안": "입지 분석 강화"}
        }
    }

    if direction not in risks or asset not in risks[direction]:
        return json.dumps({"error": "유효하지 않은 입력"}, ensure_ascii=False)

    result = risks[direction][asset]
    return json.dumps({
        "step": "리스크 평가",
        "금리방향": direction,
        "자산": asset,
        **result
    }, ensure_ascii=False, indent=2)


# =============================================================================
# 3. 에이전트 생성 (6-2 다중스텝 + 6-3 멀티에이전트)
# =============================================================================

def create_agents():
    model = ChatOpenAI(model="gpt-5.2")

    # Search Agent - 금리 정보 검색 전문 (다중 스텝 가능)
    search_agent = create_react_agent(
        model,
        tools=[search_interest_rate, compare_rates, search_rate_news],
        prompt="""당신은 금리 정보 검색 전문가입니다.

[다중 스텝 추론 가이드]
1. search_interest_rate: 먼저 기본 금리 정보 검색
2. compare_rates: 필요시 다른 국가와 비교
3. search_rate_news: 관련 뉴스로 최신 동향 파악

복잡한 질문은 여러 Tool을 순차적으로 호출하세요!
검색 결과의 출처(URL)를 반드시 포함하세요."""
    )

    # Analysis Agent - 투자 영향 분석 전문 (다중 스텝 가능)
    analysis_agent = create_react_agent(
        model,
        tools=[analyze_impact, get_strategy, assess_risk],
        prompt="""당신은 금리와 투자 분석 전문가입니다.

[다중 스텝 추론 가이드]
1. analyze_impact: 먼저 기본 영향 분석
2. get_strategy: 투자자 유형별 전략 수립
3. assess_risk: 최종 리스크 점검

투자 조언은 여러 단계의 분석을 거쳐 제공하세요!
투자 전략을 구체적으로 제시하세요."""
    )

    return model, search_agent, analysis_agent


# =============================================================================
# 4. Supervisor 패턴 구현 (6-3에서 배운 패턴)
# =============================================================================

class SupervisorDecision(BaseModel):
    next: Literal["search", "analysis", "FINISH"] = Field(
        description="다음 에이전트. search=금리검색, analysis=영향분석, FINISH=완료"
    )
    reason: str = Field(description="결정 이유")


def create_supervisor_chain(model):
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([
        ("system", """당신은 금리 분석팀 Supervisor입니다.

[팀 구성]
- search: 금리 정보 검색 (현재 금리, 금리 비교, 관련 뉴스)
- analysis: 투자 영향 분석 (영향 분석, 전략 수립, 리스크 평가)

[라우팅 가이드]
- 금리 조회/비교/뉴스 요청 → search
- 투자 영향/전략/리스크 질문 → analysis
- 종합 질문: search → analysis → FINISH

현재까지 결과: {results}

이미 충분한 정보가 모였으면 FINISH를 선택하세요."""),
        ("human", "{input}")
    ])

    return prompt | model.with_structured_output(SupervisorDecision)


# =============================================================================
# 5. 그래프 노드 함수
# =============================================================================

def supervisor_node(state: AgentState, supervisor_chain) -> AgentState:
    user_msg = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_input = user_msg[-1].content if user_msg else ""

    decision = supervisor_chain.invoke({
        "input": last_input,
        "results": json.dumps(state.get("results", {}), ensure_ascii=False)
    })

    steps = state.get("steps", [])
    steps.append(f"Supervisor → {decision.next} ({decision.reason})")

    return {"next": decision.next, "steps": steps}


def search_node(state: AgentState, search_agent) -> AgentState:
    result = search_agent.invoke({"messages": state["messages"]})
    content = result["messages"][-1].content

    steps = state.get("steps", [])
    steps.append("Search Agent: 금리 정보 검색 완료")

    return {
        "messages": [AIMessage(content=f"[🔍 검색 결과]\n{content}")],
        "results": {**state.get("results", {}), "search": content},
        "steps": steps
    }


def analysis_node(state: AgentState, analysis_agent) -> AgentState:
    # 검색 결과가 있으면 포함하여 분석
    messages = state["messages"].copy()
    if "search" in state.get("results", {}):
        messages.append(HumanMessage(content=f"참고 정보: {state['results']['search']}"))

    result = analysis_agent.invoke({"messages": messages})
    content = result["messages"][-1].content

    steps = state.get("steps", [])
    steps.append("Analysis Agent: 투자 영향 분석 완료")

    return {
        "messages": [AIMessage(content=f"[📊 분석 결과]\n{content}")],
        "results": {**state.get("results", {}), "analysis": content},
        "steps": steps
    }


def summary_node(state: AgentState, model) -> AgentState:
    results = state.get("results", {})
    steps = state.get("steps", [])

    prompt = f"""다음 정보를 바탕으로 고객에게 종합 리포트를 작성하세요.

[수집된 정보]
{json.dumps(results, ensure_ascii=False, indent=2)}

[분석 과정]
{chr(10).join(steps)}

[리포트 형식]
## 📋 요약
(핵심 내용 3줄 요약)

## 📈 금리 현황
(현재 금리 상황)

## 💡 투자 시사점
(자산별 영향 및 전략)

## ⚠️ 주의사항
(리스크 및 면책)

※ 본 정보는 참고용이며, 투자 결정은 본인 책임입니다."""

    response = model.invoke([HumanMessage(content=prompt)])

    steps.append("Summary: 종합 리포트 생성 완료")

    return {
        "messages": [AIMessage(content=response.content)],
        "steps": steps
    }


# =============================================================================
# 6. 그래프 생성
# =============================================================================

def create_graph():
    model, search_agent, analysis_agent = create_agents()
    supervisor_chain = create_supervisor_chain(model)

    workflow = StateGraph(AgentState)

    # 노드 추가 (람다로 의존성 주입)
    workflow.add_node("supervisor", lambda s: supervisor_node(s, supervisor_chain))
    workflow.add_node("search", lambda s: search_node(s, search_agent))
    workflow.add_node("analysis", lambda s: analysis_node(s, analysis_agent))
    workflow.add_node("summary", lambda s: summary_node(s, model))

    # 엣지 연결
    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        lambda s: s.get("next", "FINISH"),
        {"search": "search", "analysis": "analysis", "FINISH": "summary"}
    )
    workflow.add_edge("search", "supervisor")
    workflow.add_edge("analysis", "supervisor")
    workflow.add_edge("summary", END)

    return workflow.compile()


# =============================================================================
# 7. Streamlit UI
# =============================================================================

def main():
    st.set_page_config(page_title="?????? ?????? ??????????", page_icon="???", layout="wide")

    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_tavily = bool(os.getenv("TAVILY_API_KEY"))
    has_keys = has_openai and has_tavily

    with st.sidebar:
        st.title("????? ?????")

        if has_openai:
            st.success("??OpenAI API")
        else:
            st.error("??OPENAI_API_KEY ?????")

        if has_tavily:
            st.success("??Tavily API")
        else:
            st.error("??TAVILY_API_KEY ?????")

        st.divider()

        if st.button("??????????????????", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("??? ??????????? ??????????? ??????????")
    st.caption("6-2 ?????????? ?????? + 6-3 ???????????????(Supervisor ?????)")

    tab_chat, tab_agents, tab_examples, tab_workflow = st.tabs(
        ["Chat", "Agents", "Examples", "Workflow"]
    )

    with tab_agents:
        col1, col2 = st.columns(2)
        with col1:
            st.info("""??? **Search Agent** (????? ?????)

1?????? ?????? ???????2?????? ?????? ??3?????? ?????""")
        with col2:
            st.warning("""??? **Analysis Agent** (????? ?????)

1?????? ????? ?????? ??2?????? ????? ??3?????? ????????""")

    with tab_workflow:
        st.subheader("???????????????????")
        st.markdown("""
        **6-2 + 6-3 ?????!**

        ```
        Supervisor
        ?????? Search Agent
        ??  ???? ?????? ?????        ??  ???? ?????????????
        ??  ???? ????? ?????        ?????? Analysis Agent
            ???? ????? ??????
            ???? ????? ?????
            ???? ????????????
        ```

        ???????????????? **????? ?????**?????
        ????? Tool??????? ?????!
        """)

    with tab_examples:
        st.subheader("??? ????? ??????")

        examples = [
            "????? ?????? Fed ?????? ????????",
            "?????????????? ?????? ???????????",
            "?????? ????????????? ????????",
            "?????? ?????????????? ????? ????? ????????"
        ]

        for q in examples:
            if st.button(q, key=q, use_container_width=True):
                st.session_state.pending = q
                st.rerun()

    with tab_chat:
        if not has_keys:
            st.warning("????? .env ???????API ???? ????????????)")
        else:
            @st.cache_resource
            def get_app():
                return create_graph()

            app = get_app()

            if "messages" not in st.session_state:
                st.session_state.messages = []

            # ????? ?????? ??????
            prompt = st.session_state.pop("pending", None)

            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_input = st.chat_input("??????????????????????????)")
            if user_input:
                prompt = user_input

            if prompt:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("??? ??????????????? + ????? ????? ?????? ???.."):
                        try:
                            result = app.invoke({
                                "messages": [HumanMessage(content=prompt)],
                                "results": {},
                                "steps": []
                            })

                            # ????? ?????? ?????
                            if result.get("steps"):
                                with st.expander("??? ?????? ?????? ??????", expanded=False):
                                    for i, step in enumerate(result["steps"], 1):
                                        st.write(f"{i}. {step}")

                            answer = result["messages"][-1].content
                            st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                        except Exception as e:
                            st.error(f"?????: {str(e)}")

if __name__ == "__main__":
    main()
