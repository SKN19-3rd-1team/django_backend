# chatbot/views.py

import json

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from langchain_core.messages import HumanMessage, AIMessage

from graph.graph_builder import APP  # 우리가 만든 LangGraph 앱 (ReAct 그래프)


@csrf_exempt
def chat_view(request):
    """
    /api/chat/ 로 들어오는 요청을 처리하는 뷰.

    요청 형식 (JSON):
    {
        "message": "컴퓨터공학과에 대해 알려줘"
    }

    응답 형식 (JSON):
    {
        "assistant_message": "...멘토의 답변...",
        "state": { ... LangGraph state 전체 ... }
    }
    """
    # 1) 메서드 체크
    if request.method != "POST":
        return JsonResponse(
            {"error": "POST 메서드만 지원합니다."},
            status=405,
        )

    # 2) JSON 파싱
    try:
        body = request.body.decode("utf-8")
        data = json.loads(body) if body else {}
    except json.JSONDecodeError:
        return JsonResponse(
            {"error": "유효한 JSON 형식이 아닙니다."},
            status=400,
        )

    user_message = data.get("message")
    if not user_message:
        return JsonResponse(
            {"error": "'message' 필드는 필수입니다."},
            status=400,
        )

    # 3) LangGraph 초기 state 구성
    #    MentorState 정의를 보면 최소 messages 필드만 있어도 됨.
    state = {
        "messages": [HumanMessage(content=user_message)],
        "question": user_message,
        "interests": None,
    }

    # 4) LangGraph 실행
    try:
        result_state = APP.invoke(state)
    except Exception as e:
        # 디버깅 편하게 하기 위해 에러를 그대로 보여줌 (실서비스에서는 감추는 게 좋음)
        return JsonResponse(
            {"error": f"LangGraph 실행 중 오류: {repr(e)}"},
            status=500,
        )

    # 5) 최종 assistant 메시지 추출
    messages = result_state.get("messages", [])
    assistant_text = ""

    # 뒤에서부터 AIMessage 찾기
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            assistant_text = msg.content
            break

    # 혹시 못 찾았을 때 대비
    if not assistant_text and messages:
        last = messages[-1]
        assistant_text = getattr(last, "content", "")

    return JsonResponse(
        {
            "assistant_message": assistant_text,
            "state": result_state,  # 프론트에서 디버깅용으로 전체 state도 내려줌
        },
        json_dumps_params={"ensure_ascii": False},  # 한글 깨짐 방지
    )
