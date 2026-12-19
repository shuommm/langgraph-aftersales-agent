r"""第 7 周 · Day 2–3：用 LangGraph StateGraph 重写售后 Agent

对照昨天的 01_tool_call.py，你会发现：
  - 以前手写的 TOOLS_SCHEMA / TOOL_REGISTRY / json.loads / json.dumps 全被 @tool + ToolNode 替掉了；
  - 以前的裸 for 循环，变成了一张清清楚楚的「节点 + 箭头」状态图（StateGraph）。

运行方式（在 D:\miniwork\05_langgraph_agent 目录）：
    ..\phase0-starter\.venv\Scripts\python.exe 02_langgraph_basic.py
    ..\phase0-starter\.venv\Scripts\python.exe 02_langgraph_basic.py "同时查 ORD-1001 和 ORD-1002，哪笔退钱多？"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# 1. 读取配置 & 初始化支持工具调用的 LLM
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / "phase0-starter" / ".env")

API_KEY = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("API_KEY") or ""
API_BASE = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("API_BASE") or "https://api.deepseek.com"
MODEL = os.environ.get("AGENT_MODEL") or "deepseek-chat"
MAX_STEPS = 5

if not API_KEY:
    raise SystemExit("未找到 API Key，请检查 .env 或环境变量 DEEPSEEK_API_KEY。")

# 模拟订单数据库（与 Day 1 保持一致）
MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {"item": "降噪耳机", "amount": 599.0, "days_since_purchase": 5, "status": "已签收"},
    "ORD-1002": {"item": "机械键盘", "amount": 420.0, "days_since_purchase": 12, "status": "已签收"},
    "ORD-1003": {"item": "显示器支架", "amount": 180.0, "days_since_purchase": 25, "status": "已签收"},
}


# ------------------------------------------------------------------
# 2. 用 @tool 定义工具（自动生成说明书 + 自动参数校验，省掉 60 行手写代码！）
# ------------------------------------------------------------------
class QueryOrderArgs(BaseModel):
    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{4}$",
        description="标准订单号，必须以 ORD- 开头加 4 位数字，例如 ORD-1001",
    )


class RefundArgs(BaseModel):
    amount: float = Field(..., gt=0, description="订单支付金额（元），必须大于 0")
    days_since_purchase: int = Field(..., ge=0, description="距离购买的天数，不能为负数")


@tool(args_schema=QueryOrderArgs)
def query_order(order_id: str) -> dict[str, Any]:
    """查询订单详情（商品、金额、购买天数、状态）。当用户询问某个订单时调用。"""
    order = MOCK_ORDERS.get(order_id)
    if not order:
        return {"ok": False, "error": f"未找到订单 {order_id}，现有测试订单：{list(MOCK_ORDERS)}"}
    return {"ok": True, "order_id": order_id, **order}


@tool(args_schema=RefundArgs)
def calculate_refund(amount: float, days_since_purchase: int) -> dict[str, Any]:
    """根据订单金额和购买天数计算可退金额（7天全额，8-15天扣10%，超15天不可退）。"""
    if days_since_purchase <= 7:
        return {"ok": True, "refundable": True, "refund_amount": round(amount, 2), "rule": "7天无理由全额退"}
    if days_since_purchase <= 15:
        return {"ok": True, "refundable": True, "refund_amount": round(amount * 0.9, 2), "rule": "8-15天扣10%手续费"}
    return {"ok": True, "refundable": False, "refund_amount": 0.0, "rule": "超过15天不支持退款"}


TOOLS = [query_order, calculate_refund]

# bind_tools 相当于昨天每次发请求时写的 tools=TOOLS_SCHEMA，绑一次以后自动带上
llm = ChatOpenAI(model=MODEL, api_key=API_KEY, base_url=API_BASE, temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)


# ------------------------------------------------------------------
# 3. 定义状态（State）—— 在各个节点之间传递的“共享记录本”
# ------------------------------------------------------------------
class AgentState(TypedDict):
    # Annotated[..., add_messages] 表示：节点返回的新消息会「追加」到列表末尾，而不是覆盖旧记录
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int


# ------------------------------------------------------------------
# 4. 定义节点（Node）与条件路由（Conditional Edge）
# ------------------------------------------------------------------
def agent_node(state: AgentState) -> dict[str, Any]:
    """【大脑节点】把当前消息交给大模型思考，决定是调工具还是直接回复。"""
    reply = llm_with_tools.invoke(state["messages"])
    return {
        "messages": [reply],
        "steps": state["steps"] + 1,
    }


# 【工具节点】LangGraph 官方自带的“安检员 + 跑腿小哥”：
# 自动读取 tool_calls -> 校验参数 -> 执行函数 -> 包装成 ToolMessage 写回 messages
tool_node = ToolNode(TOOLS)


def should_continue(state: AgentState) -> str:
    """【路口红绿灯】决定下一步走向 tools 节点，还是直接 END 结束。"""
    last_msg = state["messages"][-1]
    if state["steps"] >= MAX_STEPS:
        return END
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return END


# ------------------------------------------------------------------
# 5. 连线组装成 StateGraph 状态图并编译
# ------------------------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

graph = builder.compile()


# ------------------------------------------------------------------
# 6. 运行并实时观察“球在各个节点之间怎么流转”
# ------------------------------------------------------------------
def run_graph(question: str) -> None:
    print("=" * 68)
    print(f"用户提问：{question}")
    print("=" * 68)

    init_state: AgentState = {
        "messages": [
            SystemMessage(content="你是电商售后助手。遇到订单与退款计算必须调用工具，禁止编造数据。"),
            HumanMessage(content=question),
        ],
        "steps": 0,
    }

    final_answer = ""
    # stream_mode="updates" 会在每个节点刚跑完时，吐出这一步新增的状态变化
    for event in graph.stream(init_state, stream_mode="updates"):
        for node_name, update in event.items():
            print(f"\n➡️ 经过节点 [{node_name}]")
            if node_name == "agent":
                msg = update["messages"][-1]
                print(f"   当前步数：{update['steps']}/{MAX_STEPS}")
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"   🔧 决定调用：{tc['name']}({tc['args']})")
                else:
                    final_answer = msg.content
            elif node_name == "tools":
                for tool_msg in update["messages"]:
                    print(f"   📦 工具返回 [{tool_msg.name}]：{tool_msg.content}")

    print(f"\n✅ 最终回答：\n{final_answer}")


if __name__ == "__main__":
    print("=== LangGraph 自动生成的 Mermaid 状态图 ===")
    print(graph.get_graph().draw_mermaid())

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "帮我查一下订单 ORD-1002 的状态，现在申请退款能退多少钱？"
    run_graph(question)
