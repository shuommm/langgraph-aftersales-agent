r"""第 7 周 · Day 1：零框架手写 Function Calling（工具调用）

目标：不依赖任何 Agent 框架，只用 openai SDK + Pydantic，亲眼看清大模型
「决定调工具 → 本地执行并校验参数 → 把结果塞回 messages → 产出最终回答」的完整过程。

运行方式（在 D:\miniwork\05_langgraph_agent 目录）：
    ..\phase0-starter\.venv\Scripts\python.exe 01_tool_call.py
    ..\phase0-starter\.venv\Scripts\python.exe 01_tool_call.py "查一下订单 1002 能不能退钱"
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# ------------------------------------------------------------------
# 1. 读取配置（优先本目录 .env，其次复用 phase0-starter/.env 或系统环境变量）
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / "phase0-starter" / ".env")

API_KEY = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("API_KEY") or ""
API_BASE = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("API_BASE") or "https://api.deepseek.com"
MODEL = os.environ.get("AGENT_MODEL") or "deepseek-chat"

if not API_KEY:
    raise SystemExit("未找到 API Key，请检查 .env 或环境变量 DEEPSEEK_API_KEY。")

client = OpenAI(api_key=API_KEY, base_url=API_BASE)

# ------------------------------------------------------------------
# 2. 模拟业务数据 & 定义工具参数校验（Pydantic）
# ------------------------------------------------------------------
MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {"item": "降噪耳机", "amount": 599.0, "days_since_purchase": 5, "status": "已签收"},
    "ORD-1002": {"item": "机械键盘", "amount": 420.0, "days_since_purchase": 12, "status": "已签收"},
    "ORD-1003": {"item": "显示器支架", "amount": 180.0, "days_since_purchase": 25, "status": "已签收"},
}


class QueryOrderArgs(BaseModel):
    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{4}$",
        description="标准订单号，必须以 ORD- 开头加 4 位数字，例如 ORD-1001",
    )


class RefundArgs(BaseModel):
    amount: float = Field(..., gt=0, description="订单支付金额（元），必须大于 0")
    days_since_purchase: int = Field(..., ge=0, description="距离购买的天数，不能为负数")


def query_order(args: QueryOrderArgs) -> dict[str, Any]:
    """根据订单号查询订单详情。"""
    order = MOCK_ORDERS.get(args.order_id)
    if not order:
        return {"ok": False, "error": f"未找到订单 {args.order_id}，现有测试订单为：{list(MOCK_ORDERS)}"}
    return {"ok": True, "order_id": args.order_id, **order}


def calculate_refund(args: RefundArgs) -> dict[str, Any]:
    """按售后规则计算可退款金额：7天内全额，8-15天扣10%手续费，超过15天不可退。"""
    if args.days_since_purchase <= 7:
        return {"ok": True, "refundable": True, "refund_amount": round(args.amount, 2), "rule": "7天无理由全额退"}
    if args.days_since_purchase <= 15:
        refund = round(args.amount * 0.9, 2)
        return {"ok": True, "refundable": True, "refund_amount": refund, "rule": "8-15天扣除10%折旧/手续费"}
    return {"ok": True, "refundable": False, "refund_amount": 0.0, "rule": "超过15天不支持退款"}


def submit_refund(args: QueryOrderArgs) -> dict[str, Any]:
    """正式提交退款申请（危险操作，必须经过人工确认）。"""
    order = MOCK_ORDERS.get(args.order_id)
    if not order:
        return {"ok": False, "error": f"未找到订单 {args.order_id}，现有测试订单为：{list(MOCK_ORDERS)}"}

    confirm = input(
        f"⚠️ 危险操作：确认给 {args.order_id}（{order['item']}，{order['amount']}元）发起退款吗？(y/n): "
    ).strip().lower()
    if confirm != "y":
        return {"ok": False, "cancelled": True, "message": "人工审核拒绝，已取消退款申请"}

    order["status"] = "已提交退款"
    return {"ok": True, "order_id": args.order_id, "message": "退款申请已正式提交"}


# 工具注册表：名称 -> (Pydantic 校验模型, 真实 Python 函数)
TOOL_REGISTRY = {
    "query_order": (QueryOrderArgs, query_order),
    "calculate_refund": (RefundArgs, calculate_refund),
    "submit_refund": (QueryOrderArgs, submit_refund),
}

# 发给大模型的「工具说明书」（由 Pydantic 自动生成 JSON Schema，不用手写易错的字典）
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "查询订单详情（商品、金额、购买天数、状态）。当用户询问某个订单时调用。",
            "parameters": QueryOrderArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "根据订单金额和购买天数计算可退金额。查完订单且用户问退款时调用。",
            "parameters": RefundArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_refund",
            "description": "正式提交退款申请（危险操作，需要人工确认）。仅当用户明确要求提交退款时调用。",
            "parameters": QueryOrderArgs.model_json_schema(),
        },
    },
]


def execute_tool(name: str, raw_arguments: str) -> str:
    """安全执行工具：解析 JSON -> Pydantic 校验 -> 调用函数。出错时把报错信息回传给模型自愈。"""
    if name not in TOOL_REGISTRY:
        return json.dumps({"ok": False, "error": f"未知工具：{name}"}, ensure_ascii=False)

    schema_cls, func = TOOL_REGISTRY[name]
    try:
        parsed_json = json.loads(raw_arguments or "{}")
        validated = schema_cls.model_validate(parsed_json)
        result = func(validated)
    except json.JSONDecodeError as exc:
        result = {"ok": False, "error": f"参数不是合法 JSON：{exc}"}
    except ValidationError as exc:
        # 故意把校验错误原样返回给模型，看它下一轮如何自己纠正参数！
        result = {"ok": False, "error": f"参数校验失败，请按要求修正后重试：{exc.errors()}"}
    return json.dumps(result, ensure_ascii=False)


# ------------------------------------------------------------------
# 3. 零框架 Function Calling 核心主循环（带最大步数护栏）
# ------------------------------------------------------------------
def run_tool_agent(user_question: str, max_steps: int = 5) -> None:
    print("=" * 68)
    print(f"用户提问：{user_question}")
    print("=" * 68)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "你是电商售后助手。遇到订单和退款计算问题必须调用工具，禁止自己编造数据。"
                "如果工具返回参数校验失败，请根据错误提示修正参数后重新调用。"
            ),
        },
        {"role": "user", "content": user_question},
    ]

    total_tokens = 0

    for step in range(1, max_steps + 1):
        print(f"\n--- [第 {step} 轮调用大模型] ---")
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,
            temperature=0,
        )

        if response.usage:
            total_tokens += response.usage.total_tokens
            print(
                f"本轮 Token：输入={response.usage.prompt_tokens}, "
                f"输出={response.usage.completion_tokens}, 累计={total_tokens}"
            )

        msg = response.choices[0].message

        # 情况 A：模型不再需要工具，直接给出最终答案 -> 结束循环！
        if not msg.tool_calls:
            print(f"\n✅ 最终回答：\n{msg.content}")
            return

        # 情况 B：模型决定调用 1 个或多个工具 -> 必须先把 assistant 消息原样放进历史
        messages.append(msg.model_dump(exclude_none=True))

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            print(f"🔧 模型请求调用工具：{fn_name}({fn_args})")

            tool_output = execute_tool(fn_name, fn_args)
            print(f"📦 本地执行返回结果：{tool_output}")

            # 把工具执行结果以 role="tool" 塞回 messages（必须对应同一个 tool_call_id）
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

    print(f"\n⚠️ 已达到最大步数上限 ({max_steps})，强制终止循环，防止烧光额度。")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_tool_agent(" ".join(sys.argv[1:]))
    else:
        # 演示 1：多步串联调用（先查订单 -> 再算退款）
        run_tool_agent("帮我查一下订单 ORD-1002 的状态，现在申请退款能退多少钱？")
        print()
        # 演示 2：观察参数自愈（用户给了不规范订单号 1003）
        run_tool_agent("我之前买了个东西订单号是 1003，还能退货吗？")
