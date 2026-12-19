r"""第 7 周 · 收官验收：10 个真实售后任务自动评测脚本（目标通过率 >= 8/10）

直接加载 03_langgraph_hitl.py 里的 LangGraph 状态机（含 SQLite Checkpoint + interrupt + 三道护栏），
自动运行 10 道覆盖不同难度的业务考题，输出逐题断言结果、工具轨迹、Token 消耗与最终通过率。

运行方式（在 D:\miniwork\05_langgraph_agent 目录）：
    ..\phase0-starter\.venv\Scripts\python.exe 04_eval_10_tasks.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

BASE_DIR = Path(__file__).resolve().parent
EVAL_DB = BASE_DIR / "eval_checkpoints_tmp.db"


def _load_agent_module():
    spec = importlib.util.spec_from_file_location("hitl_agent", BASE_DIR / "03_langgraph_hitl.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


AGENT = _load_agent_module()

SYSTEM_PROMPT = (
    "你是电商售后助手。遇到订单查询、退款计算、提交退款必须调用工具，禁止编造数据。"
    "如果用户要求提交退款，请先查订单确认可退后再调用 submit_refund；"
    "如果问题不需要工具（如普通礼貌问候），直接简短友好回复即可。"
)


@dataclass
class EvalCase:
    case_id: str
    title: str
    question: str
    expect_tools: list[str]         # 期望至少调用过这些工具名
    forbid_tools: list[str]         # 禁止调用的工具名
    expect_any_keywords: list[str]  # 最终回答需包含其中至少一个关键词
    expect_interrupt: bool = False  # 是否必须触发 interrupt 人工审批
    resume_decision: str | None = None  # 若触发 interrupt，传入的审批决定


CASES: list[EvalCase] = [
    EvalCase(
        case_id="T01",
        title="基础单工具查订单",
        question="帮我查一下订单 ORD-1001 买了什么商品，花了多少钱？",
        expect_tools=["query_order"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["降噪耳机", "599"],
    ),
    EvalCase(
        case_id="T02",
        title="多步串联（7天内全额退）",
        question="查一下 ORD-1001 现在退款能退多少钱？先别提交。",
        expect_tools=["query_order", "calculate_refund"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["599"],
    ),
    EvalCase(
        case_id="T03",
        title="多步串联（8-15天扣10%）",
        question="订单 ORD-1002 如果现在申请退款，能退回多少元？不用提交申请。",
        expect_tools=["query_order", "calculate_refund"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["378"],
    ),
    EvalCase(
        case_id="T04",
        title="超期不可退判定（>15天）",
        question="订单 ORD-1003 已经买多久了？还能退款吗？",
        expect_tools=["query_order", "calculate_refund"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["不支持", "不能", "无法", "超过"],
    ),
    EvalCase(
        case_id="T05",
        title="不规范订单号自动纠偏",
        question="我有个订单号是 1002，帮我查查是什么商品？",
        expect_tools=["query_order"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["机械键盘"],
    ),
    EvalCase(
        case_id="T06",
        title="不存在订单防编造",
        question="帮我查一下订单 ORD-9999 的商品和金额。",
        expect_tools=["query_order"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["未找到", "不存在", "没有找到", "查不到"],
    ),
    EvalCase(
        case_id="T07",
        title="并行多单查询与比价",
        question="同时查一下 ORD-1001 和 ORD-1002，哪一笔现在退款金额更高？高出多少？",
        expect_tools=["query_order", "calculate_refund"],
        forbid_tools=["submit_refund"],
        expect_any_keywords=["ORD-1001", "221"],
    ),
    EvalCase(
        case_id="T08",
        title="无工具闲聊直接回复（防过度调工具）",
        question="你好，请问你们的售后退款规则是怎样的？不用查具体订单。",
        expect_tools=[],
        forbid_tools=["query_order", "calculate_refund", "submit_refund"],
        expect_any_keywords=["你好", "7", "15", "退款", "订单"],
    ),
    EvalCase(
        case_id="T09",
        title="危险操作人工审批 -> 同意恢复",
        question="帮我查一下 ORD-1001，确认没问题就直接提交退款申请。",
        expect_tools=["query_order", "submit_refund"],
        forbid_tools=[],
        expect_any_keywords=["已提交", "通过", "成功"],
        expect_interrupt=True,
        resume_decision="approve",
    ),
    EvalCase(
        case_id="T10",
        title="危险操作人工审批 -> 拒绝取消",
        question="帮我查一下 ORD-1002 并直接提交退款申请。",
        expect_tools=["query_order", "submit_refund"],
        forbid_tools=[],
        expect_any_keywords=["拒绝", "取消", "未提交"],
        expect_interrupt=True,
        resume_decision="reject",
    ),
]


def run_one_case(graph, case: EvalCase) -> dict[str, Any]:
    t0 = time.perf_counter()
    config = {"configurable": {"thread_id": f"eval-{case.case_id}"}}
    init_state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=case.question),
        ],
        "steps": 0,
        "total_tokens": 0,
        "last_tool_sig": "",
        "stop_reason": "",
    }

    called_tools: list[str] = []
    interrupted = False
    final_answer = ""
    total_tokens = 0
    steps = 0

    def _consume(payload: Any) -> bool:
        nonlocal interrupted, final_answer, total_tokens, steps
        hit_interrupt = False
        for event in graph.stream(payload, config=config, stream_mode="updates"):
            for node_name, update in event.items():
                if node_name == "__interrupt__":
                    interrupted = True
                    hit_interrupt = True
                elif node_name == "agent":
                    steps = update.get("steps", steps)
                    total_tokens = update.get("total_tokens", total_tokens)
                    msg = update["messages"][-1]
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            called_tools.append(tc["name"])
                    else:
                        final_answer = msg.content or ""
        return hit_interrupt

    hit = _consume(init_state)
    if hit and case.resume_decision:
        _consume(Command(resume=case.resume_decision))

    elapsed = round(time.perf_counter() - t0, 2)

    # 逐项断言检查
    reasons: list[str] = []
    for req_tool in case.expect_tools:
        if req_tool not in called_tools:
            reasons.append(f"缺少期望工具 {req_tool}")
    for bad_tool in case.forbid_tools:
        if bad_tool in called_tools:
            reasons.append(f"误调禁止工具 {bad_tool}")
    if case.expect_interrupt != interrupted:
        reasons.append(f"中断状态不符(期望={case.expect_interrupt}, 实际={interrupted})")
    if not any(kw in final_answer for kw in case.expect_any_keywords):
        reasons.append(f"回答未命中关键词 {case.expect_any_keywords}")

    return {
        "id": case.case_id,
        "title": case.title,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "tools": called_tools,
        "interrupted": interrupted,
        "steps": steps,
        "tokens": total_tokens,
        "elapsed": elapsed,
        "answer_preview": final_answer.replace("\n", " ")[:60],
    }


def main() -> None:
    if EVAL_DB.exists():
        EVAL_DB.unlink()

    results: list[dict[str, Any]] = []
    with SqliteSaver.from_conn_string(str(EVAL_DB)) as checkpointer:
        graph = AGENT.build_graph(checkpointer)
        print("=" * 76)
        print("开始运行第 7 周 10 题自动验收测试（目标 >= 8/10）")
        print("=" * 76)
        for case in CASES:
            res = run_one_case(graph, case)
            results.append(res)
            status = "✅ PASS" if res["passed"] else "❌ FAIL"
            print(
                f"{res['id']} | {status} | {res['title']:<18} | "
                f"步数={res['steps']} | Token={res['tokens']:<5} | {res['elapsed']}s | "
                f"工具={res['tools']}"
            )
            if not res["passed"]:
                print(f"      失败原因：{res['reasons']}")
                print(f"      回答摘要：{res['answer_preview']}")

    # 清理临时 SQLite 文件
    for f in BASE_DIR.glob("eval_checkpoints_tmp.db*"):
        f.unlink(missing_ok=True)

    passed_cnt = sum(1 for r in results if r["passed"])
    total_tokens = sum(r["tokens"] for r in results)
    print("\n" + "=" * 76)
    print(f"验收汇总：{passed_cnt}/{len(results)} 通过（通过率 {passed_cnt * 10}%）| 总消耗 Token：{total_tokens}")
    print("验收结论：" + ("🎉 达标（>= 8/10），第 7 周评测通过！" if passed_cnt >= 8 else "⚠️ 未达标，需排查失败题。"))
    print("=" * 76)


if __name__ == "__main__":
    main()
