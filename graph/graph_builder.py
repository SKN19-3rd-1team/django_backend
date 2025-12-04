# backend/graph/graph_builder.py

"""
REACT_APP = build_react_graph()
MAJOR_APP = build_major_graph()
APP = REACT_APP  # 기본값은 ReAct 그래프
django view에서 가져다 쓸 수 있게 위와 같이 저장
"""


"""
LangGraph 그래프를 빌드하는 팩토리 함수들을 정의합니다.

이 파일은 두 가지 다른 그래프 구조를 생성합니다:
1. **ReAct 그래프**: LLM이 자율적으로 tool을 호출하는 에이전트 패턴
2. **Major 그래프**: 온보딩 기반 전공 추천 전용
"""




from langgraph.graph import StateGraph
from langgraph.constants import END
from langgraph.prebuilt import ToolNode

from .state import MentorState
from .nodes import (
    agent_node,
    should_continue,
    tools,
    recommend_majors_node,
)


def build_graph(mode: str = "react"):
    """
    멘토 시스템 그래프를 빌드합니다.

    Args:
        mode: 그래프 실행 모드
            - "react": ReAct 에이전트 방식 (LLM이 tool 호출 여부 자율 결정)
            - "major": 온보딩 기반 전공 추천 전용

    Returns:
        Compiled LangGraph application

    Raises:
        ValueError: 지원하지 않는 mode가 입력된 경우
    """
    if mode == "react":
        return build_react_graph()
    elif mode == "major":  # 온보딩 기반 전공 추천 파이프라인 전용
        return build_major_graph()
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'react' or 'major'.")


def build_react_graph():
    """
    ReAct 스타일 에이전트 그래프를 빌드합니다.

    ** 그래프 구조 **
    [시작] → agent ⇄ tools → agent → [종료]
                ↓
               END

    ** 실행 플로우 **
    1. agent_node: LLM이 질문 분석하고 tool 호출 필요 여부 결정
    2. should_continue: tool_calls 확인
       - tool_calls 있음 → tools 노드로
       - tool_calls 없음 → 종료
    3. tools 노드: 실제 툴 실행
    4. agent_node로 복귀: LLM이 tool 결과 보고 답변 생성

    ** 특징 **
    - LLM이 자율적으로 tool 사용 결정
    - 필요시 여러 번 tool 호출 가능 (반복 루프)
    - Agentic한 동작
    """
    graph = StateGraph(MentorState)

    # 노드 추가
    graph.add_node("agent", agent_node)          # 핵심 에이전트 노드
    graph.add_node("tools", ToolNode(tools))     # 툴 실행 노드

    # 시작점 설정
    graph.set_entry_point("agent")

    # agent → (tools 또는 END) 분기
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",  # tool_calls 있으면 tools 노드로
            "end": END,        # 없으면 종료
        },
    )

    # tools 실행 후 다시 agent로 돌아감 (반복 가능)
    graph.add_edge("tools", "agent")

    # 그래프 컴파일 (실행 가능한 앱으로 변환)
    app = graph.compile()
    return app


def build_major_graph():
    """
    온보딩 기반 전공 추천 전용 그래프.
    """
    graph = StateGraph(MentorState)
    graph.add_node("recommend", recommend_majors_node)
    graph.set_entry_point("recommend")
    graph.add_edge("recommend", END)
    return graph.compile()


# ==================== 여기부터 Django에서 바로 쓸 전역 앱 ====================

# ReAct 기반 챗봇 그래프
REACT_APP = build_react_graph()

# 온보딩 전공 추천 전용 그래프
MAJOR_APP = build_major_graph()

# 기본 앱(일반 챗봇)은 ReAct 그래프로 사용
APP = REACT_APP
