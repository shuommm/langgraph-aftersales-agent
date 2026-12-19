r"""第 7 周 · Day 4–5：LangGraph 断点续跑（SQLite Checkpoint）+ 人工审批（interrupt）+ 安全护栏

核心升级（相比 02_langgraph_basic.py 只多加了 3 块）：
  1. SQLite Checkpoint：每过一个节点自动存盘到 agent_checkpoints.db，关掉程序再重启也能接着跑；
  2. Human-in-the-loop（interrupt）：遇到危险工具 submit_refund 自动冻结暂停并存盘，等外部审批后用 Command(resume=...) 唤醒；
  3. 三道护栏：最大步数（MAX_STEPS）+ 重复动作检测（防死循环反复调同一工具）+ Token 预算上限（MAX_TOKENS）。

运行方式（在 D:\miniwork\05_langgraph_agent 目录）：
  # 方式 1：跨进程真实演示「暂停存盘 -> 退出程序 -> 从断点唤醒」
  ..\phase0-starter\.venv\Scripts\python.exe 03_langgraph_hitl.py --thread demo1 "帮我查一下 ORD-1001 并提交退款"
  ..\phase0-starter\.venv\Scripts\python.exe 03_langgraph_hitl.py --thread demo1 --resume approve
  # （或把 approve 换成 reject 测试人工拒绝！）

  # 方式 2：不带参数直接运行（交互式一轮完整体验）
  ..\phase0-starter\.venv\Scripts\python.exe 03_langgraph_hitl.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# 1. 配置与安全护栏常量
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "agent_checkpoints.db"

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / "phase0-starter" / ".env")

API_KEY = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("API_KEY") or ""
API_BASE = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("API_BASE") or "https://api.deepseek.com"
MODEL = os.environ.get("AGENT_MODEL") or "deepseek-chat"

MAX_STEPS = 6       # 护栏 1：最大思考步数
MAX_TOKENS = 8000   # 护栏 2：单次会话 Token 预算上限

if not API_KEY:
    raise SystemExit("未找到 API Key，请检查 .env 或环境变量 DEEPSEEK_API_KEY。")

MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {"item": "降噪耳机", "amount": 599.0, "days_since_purchase": 5, "status": "已签收"},
    "ORD-1002": {"item": "机械键盘", "amount": 420.0, "days_since_purchase": 12, "status": "已签收"},
    "ORD-1003": {"item": "显示器支架", "amount": 180.0, "days_since_purchase": 25, "status": "已签收"},
}


# ------------------------------------------------------------------
# 2. 定义工具（含 1 个会触发 interrupt 人工审批的危险工具）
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
    """查询订单详情（商品、金额、购买天数、状态）。"""
    order = MOCK_ORDERS.get(order_id)
    if not order:
        return {"ok": False, "error": f"未找到订单 {order_id}，现有测试订单：{list(MOCK_ORDERS)}"}
    return {"ok": True, "order_id": order_id, **order}


@tool(args_schema=RefundArgs)
def calculate_refund(amount: float, days_since_purchase: int) -> dict[str, Any]:
    """按售后规则计算可退金额：7天内全额，8-15天扣10%，超15天不可退。"""
    if days_since_purchase <= 7:
        return {"ok": True, "refundable": True, "refund_amount": round(amount, 2), "rule": "7天无理由全额退"}
    if days_since_purchase <= 15:
        return {"ok": True, "refundable": True, "refund_amount": round(amount * 0.9, 2), "rule": "8-15天扣10%手续费"}
    return {"ok": True, "refundable": False, "refund_amount": 0.0, "rule": "超过15天不支持退款"}


@tool(args_schema=QueryOrderArgs)
def submit_refund(order_id: str) -> dict[str, Any]:
    """正式提交退款申请（危险操作，会自动暂停并等待人工审批）。"""
    order = MOCK_ORDERS.get(order_id)
    if not order:
        return {"ok": False, "error": f"未找到订单 {order_id}，现有测试订单：{list(MOCK_ORDERS)}"}

    # ★ 核心魔法：interrupt() 会把当前状态冻结存进 SQLite 并立刻暂停整张图！
    # 等外部审批后用 Command(resume="approve") 唤醒时，interrupt() 会直接返回 "approve"
    decision = interrupt(
        {
            "action": "submit_refund",
            "order_id": order_id,
            "item": order["item"],
            "amount": order["amount"],
            "question": f"是否同意为订单 {order_id}（{order['item']}，{order['amount']}元）正式提交退款？(approve/reject)",
        }
    )

    if str(decision).strip().lower() not in ("approve", "y", "yes", "同意"):
        return {"ok": False, "cancelled": True, "message": f"人工审批拒绝（决定：{decision}），已取消退款"}

    return {
        "ok": True,
        "order_id": order_id,
        "status": "已提交退款",
        "message": f"人工审批通过，订单 {order_id}（{order['item']}）退款申请已正式提交！",
    }


TOOLS = [query_order, calculate_refund, submit_refund]
llm = ChatOpenAI(model=MODEL, api_key=API_KEY, base_url=API_BASE, temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)


# ------------------------------------------------------------------
# 3. 升级版状态本（增加：累计 token、上一轮工具签名、终止原因）
# ------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    total_tokens: int
    last_tool_sig: str
    stop_reason: str


def _tool_signature(tool_calls: list[dict[str, Any]]) -> str:
    """把本轮工具调用转成稳定字符串，用来检测模型是否陷入重复调用死循环。"""
    normalized = [(tc.get("name"), tc.get("args")) for tc in tool_calls]
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True)


# ------------------------------------------------------------------
# 4. 节点与带三道护栏的条件路由
# ------------------------------------------------------------------
def agent_node(state: AgentState) -> dict[str, Any]:
    """【大脑节点】思考下一步，并累计真实 Token 消耗。"""
    reply = llm_with_tools.invoke(state["messages"])

    usage = getattr(reply, "usage_metadata", None) or {}
    added_tokens = int(usage.get("total_tokens", 0))
    new_total = state["total_tokens"] + added_tokens

    stop_reason = ""
    current_sig = _tool_signature(reply.tool_calls) if getattr(reply, "tool_calls", None) else ""

    if state["steps"] + 1 >= MAX_STEPS and current_sig:
        stop_reason = f"达到最大步数上限 ({MAX_STEPS})"
    elif new_total >= MAX_TOKENS and current_sig:
        stop_reason = f"超出 Token 预算上限 ({new_total}/{MAX_TOKENS})"
    elif current_sig and current_sig == state["last_tool_sig"]:
        # 护栏 3：如果连续两轮发出完全一模一样的工具调用，说明陷入死循环，直接拦截！
        stop_reason = f"检测到重复工具调用死循环：{current_sig}"

    return {
        "messages": [reply],
        "steps": state["steps"] + 1,
        "total_tokens": new_total,
        "last_tool_sig": current_sig,
        "stop_reason": stop_reason,
    }


tool_node = ToolNode(TOOLS)


def should_continue(state: AgentState) -> str:
    """【路口红绿灯】检查三道护栏，安全且有 tool_calls 才放行去 tools。"""
    if state.get("stop_reason"):
        return END
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return END


def build_graph(checkpointer: SqliteSaver):
    """组装状态图并挂载 SQLite 断点存档器。"""
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    # ★ 核心变化：比 02_langgraph_basic.py 只多传了 checkpointer=checkpointer 这一个参数！
    return builder.compile(checkpointer=checkpointer)


# ------------------------------------------------------------------
# 5. 流式打印工具 & 暂停/唤醒控制
# ------------------------------------------------------------------
def stream_and_report(graph, payload: Any, thread_id: str) -> dict[str, Any] | None:
    """运行或恢复状态图；如果遇到 interrupt 暂停，返回待审批信息，否则返回 None。"""
    config = {"configurable": {"thread_id": thread_id}}
    pending_interrupt: dict[str, Any] | None = None

    for event in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, update in event.items():
            if node_name == "__interrupt__":
                # 捕获到 LangGraph 的暂停信号！
                info = update[0].value if update else {}
                pending_interrupt = info
                print("\n⏸️ 【状态图已自动暂停并存盘到 SQLite！】")
                print(f"   存档文件：{DB_PATH.name} | 会话号 thread_id={thread_id}")
                print(f"   待审批事项：{info.get('question', info)}")
                continue

            print(f"\n➡️ 经过节点 [{node_name}]")
            if node_name == "agent":
                msg = update["messages"][-1]
                print(f"   步数：{update['steps']}/{MAX_STEPS} | 累计 Token：{update['total_tokens']}/{MAX_TOKENS}")
                if update.get("stop_reason"):
                    print(f"   🛑 触发护栏强制停止：{update['stop_reason']}")
                elif msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"   🔧 决定调用：{tc['name']}({tc['args']})")
                else:
                    print(f"\n✅ 最终回答：\n{msg.content}")
            elif node_name == "tools":
                for tool_msg in update["messages"]:
                    print(f"   📦 工具返回 [{tool_msg.name}]：{tool_msg.content}")

    return pending_interrupt


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 断点续跑 + 人工审批演示")
    parser.add_argument("question", nargs="*", help="用户提问（恢复模式时留空）")
    parser.add_argument("--thread", default="demo-session-1", help="会话编号（同一个编号才能从断点续跑）")
    parser.add_argument("--resume", choices=["approve", "reject"], help="从暂停断点恢复，传入审批结果")
    args = parser.parse_args()

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_graph(checkpointer)

        # 模式 A：从断点唤醒（跨进程恢复！）
        if args.resume:
            print("=" * 68)
            print(f"🔄 正在从 SQLite 恢复会话 thread_id={args.thread}，人工审批决定：{args.resume}")
            print("=" * 68)
            stream_and_report(graph, Command(resume=args.resume), thread_id=args.thread)
            return

        # 模式 B：发起新任务
        question = " ".join(args.question) if args.question else "帮我查一下 ORD-1001 的详情，如果满足7天全额退就直接提交退款"
        print("=" * 68)
        print(f"🚀 启动会话 thread_id={args.thread}")
        print(f"用户提问：{question}")
        print("=" * 68)

        init_state: AgentState = {
            "messages": [
                SystemMessage(
                    content=(
                        "你是电商售后助手。遇到订单查询、退款计算、提交退款必须调用工具，禁止编造数据。"
                        "如果用户要求提交退款，请先查订单确认可退后再调用 submit_refund。"
                    )
                ),
                HumanMessage(content=question),
            ],
            "steps": 0,
            "total_tokens": 0,
            "last_tool_sig": "",
            "stop_reason": "",
        }

        pending = stream_and_report(graph, init_state, thread_id=args.thread)

        # 如果带了自定义问题参数（非交互演示），停在这里退出进程，演示真正的跨进程存档！
        if pending and args.question:
            print("\n💡 程序现在已完全退出！你可以随时运行下面任意一行从断点唤醒继续执行：")
            print(f"   同意退款：python 03_langgraph_hitl.py --thread {args.thread} --resume approve")
            print(f"   拒绝退款：python 03_langgraph_hitl.py --thread {args.thread} --resume reject")
        elif pending:
            # 无参数交互模式：顺手让用户直接敲一次审批看恢复效果
            ans = input("\n👉 请输入审批决定（approve 同意 / reject 拒绝）：").strip().lower() or "reject"
            print(f"\n🔄 使用同一个 thread_id={args.thread} 从断点唤醒...")
            stream_and_report(graph, Command(resume=ans), thread_id=args.thread)


if __name__ == "__main__":
    main()
