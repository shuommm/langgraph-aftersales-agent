# LangGraph 售后智能体（作品 4 · StateGraph + 断点续跑 + 人工审批）

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-v1%20StateGraph-1C3C3C)
![SQLite](https://img.shields.io/badge/Checkpoint-SQLite-003B57?logo=sqlite&logoColor=white)
![Eval](https://img.shields.io/badge/10--Task%20Eval-8%2F10%20(80%25)-2EA44F)

一个从**零框架手写 Function Calling** 渐进演进到 **LangGraph v1 状态机（StateGraph）** 的可控 AI Agent 项目。  
支持多步自主决策、并行工具调用、**SQLite 跨进程断点续跑（Checkpoint）**、**危险操作人工审批暂停（`interrupt` / `Command(resume)`）**，以及**最大步数 / Token 预算 / 重复动作死循环拦截**三道护栏。

---

## 系统状态图与节点说明

```mermaid
flowchart TD
    S(["START 开始"]) --> A["agent 节点（大模型思考 + 累计 Token + 死循环检测）"]
    A -. "条件路由 should_continue：安全且有 tool_calls" .-> T["tools 节点（ToolNode 执行工具）"]
    A -. "条件路由：无 tool_calls 或触发护栏" .-> E(["END 结束"])
    T --> A

    T -. "危险工具 submit_refund 触发 interrupt()" .-> P["⏸️ 冻结状态并存盘到 SQLite（thread_id）"]
    P -. "外部审批 Command(resume='approve'/'reject')" .-> T
```

| 节点 / 组件 | 存在原因 |
| :--- | :--- |
| **`AgentState`** | 跨节点共享状态本：用 `add_messages` 累加对话历史，同时追踪 `steps`、`total_tokens`、`last_tool_sig` 和 `stop_reason` |
| **`agent` 节点** | 负责调用绑定工具的 LLM，更新步数与真实 Token 消耗，并检测连续重复工具调用死循环 |
| **`tools` 节点 (`ToolNode`)** | 官方工具执行器：自动完成参数 Pydantic 校验、并行调用多个工具、包装 `ToolMessage` 回写状态本 |
| **`should_continue` 条件边** | 站在 `agent` 出口的分岔口交警：触发任何一道护栏或无工具请求时指向 `END`，否则放行去 `tools` |
| **`SqliteSaver` + `interrupt()`** | 每过一个节点自动存盘到 `agent_checkpoints.db`；遇到高危工具 `submit_refund` 自动冻结并退出进程，等外部审批后凭同一 `thread_id` 从断点恢复 |

---

## 渐进式代码结构

```text
05_langgraph_agent/
├── 01_tool_call.py         # Day 1：零框架纯手写 Function Calling（理解底层循环、Pydantic 校验自愈）
├── 02_langgraph_basic.py   # Day 2–3：升级为 LangGraph StateGraph（@tool + ToolNode + 条件路由）
├── 03_langgraph_hitl.py    # Day 4–5：完整版 Agent（SQLite 断点续跑 + interrupt 人工审批 + 三道护栏）
├── 04_eval_10_tasks.py     # Day 6：10 道真实售后场景自动验收评测脚本
├── requirements.txt        # 精简依赖清单
├── .env.example            # 环境变量模板
├── .gitignore              # 自动屏蔽 .env 与本地 SQLite 数据库
└── README.md               # 项目文档与评测报告
```

---

## 快速开始

### 1. 克隆并安装依赖

```powershell
git clone https://github.com/shuommm/langgraph-aftersales-agent.git
cd langgraph-aftersales-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置环境变量

```powershell
copy .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```

### 3. 体验核心功能：跨进程断点续跑 + 人工审批

```powershell
# 进程 1：发起含危险操作的请求，运行到 submit_refund 时自动存盘到 SQLite 并退出进程
python 03_langgraph_hitl.py --thread demo1 "帮我查一下 ORD-1001 并提交退款"

# 进程 2（全新进程）：使用同一个 thread_id 唤醒审批，不重跑前面已查过的步骤！
python 03_langgraph_hitl.py --thread demo1 --resume approve
# 也可测试人工拒绝：--resume reject
```

### 4. 一键运行 10 题自动验收

```powershell
python 04_eval_10_tasks.py
```

---

## 10 题实测验收报告（DeepSeek `deepseek-chat`）

实测结果：**8 / 10 通过（通过率 80%，达标线 ≥ 80%）** | 总耗时 `35s` | 累计消耗 `20,182` Token。

| 编号 | 评测场景 | 结果 | 步数 | Token | 实际工具轨迹 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| T01 | 基础单工具查订单 | ✅ PASS | 2 | 1438 | `query_order` |
| T02 | 多步串联（7天内全额退） | ✅ PASS | 3 | 2339 | `query_order → calculate_refund` |
| T03 | 多步串联（8–15天扣10%） | ✅ PASS | 3 | 2353 | `query_order → calculate_refund` |
| T04 | 超期不可退判定（>15天） | ❌ FAIL | 2 | 1467 | `query_order`（见下方分析） |
| T05 | 不规范订单号自动纠偏 | ❌ FAIL | 1 | 662 | `[]`（见下方分析） |
| T06 | 不存在订单防编造 | ✅ PASS | 2 | 1410 | `query_order` |
| T07 | 并行多单查询与比价 | ✅ PASS | 3 | 2826 | `query_order ×2 → calculate_refund ×2` |
| T08 | 无工具闲聊直接回复 | ✅ PASS | 1 | 699 | `[]` |
| T09 | 危险操作人工审批 → 同意恢复 | ✅ PASS | 4 | 3577 | `query_order → calculate_refund → submit_refund` |
| T10 | 危险操作人工审批 → 拒绝取消 | ✅ PASS | 4 | 3411 | `query_order → calculate_refund → submit_refund` |

### 失败样本分析（真实观察）
1. **T04（规则泄漏导致跳过工具）**：工具描述中写明了“超 15 天不可退”，模型查到 25 天后自行按描述给出了正确答案，跳过了 `calculate_refund` 工具。**改进方向**：不在工具描述中泄露完整计算公式，强制模型统一走代码算账。
2. **T05（保守校验 vs 自动纠偏）**：面对缺少 `ORD-` 前缀的 `1002`，模型受正则约束未擅自猜测，而是向用户二次确认。在严谨售后场景中，这种“反问确认”其实比盲猜更安全。

---

## 架构选型判断：什么时候**不要**用 Agent？

| 范式 | 适用场景 | 成本与可控性 | 选型结论 |
| :--- | :--- | :--- | :--- |
| **Workflow-first（固定工作流）** | 步骤明确固定（如：收单 → 查库 → 按模板发通知） | 最低成本、100% 可预测 | **能用工作流解决的场景，坚决不用 Agent！** |
| **ReAct（本项目采用）** | 步骤取决于中间结果、需要按需调 2–6 个工具（如动态售后、故障排查） | 中等成本，配合护栏与人工审批可控 | **多步工具协作的默认首选** |
| **Plan-and-Execute（先规划再执行）** | 超长复杂任务（如 10+ 步深度调研报告、跨模块重构），需全局大纲防跑偏 | 较高成本，但全局一致性更好 | 任务超过 5–6 步、容易边做边忘目标时再上 |
