# Supervisor 多 Agent 流水线：技术调研报告（LangGraph + LangChain）

一个**尽可能简单**的 supervisor 编排示例：1 个主 agent + 2 个子 agent，
任务流程 = **1 个并行步骤 + 2 个串行步骤**，两个子 agent 各自被调用两次，
其状态从流程开始持续到结束（由检查点 + reducer 保证）。

## 1. 场景构思

> 目标：生产一份《LangGraph 多智能体编排技术调研报告》。

| 角色 | 职责 | 被调用次数 |
|---|---|---|
| **Supervisor（主 agent）** | 总编排者：LLM 结构化输出决策，向子 agent 派发任务、决定下一步 | 4 次（循环） |
| **Agent A（技术调研员）** | 步骤0 调研 LangGraph 状态机制；步骤2 接棒润色终稿 | 2 次 |
| **Agent B（文档撰写员）** | 步骤0 调研 LangChain 工具调用；步骤1 接棒撰写草稿 | 2 次 |

### 任务流程（三步）

```
步骤0（并行）   Supervisor ──Send──▶ Agent A 调研  ──┐
                │                                    ├─▶ Supervisor（汇合）
                └──Send──▶ Agent B 调研  ────────────┘
步骤1（串行）   Supervisor ─────────▶ Agent B 撰写草稿（读取 A 笔记 + 自己的笔记）
步骤2（串行）   Supervisor ─────────▶ Agent A 润色终稿（读取自己的旧笔记 + B 的草稿）
步骤3（结束）   Supervisor ─────────▶ 交付
```

- **并行**：步骤0 中 A、B 同时调研，互不等待（图中时间戳相同）。
- **串行**：步骤1 必须等步骤0 双方笔记就绪；步骤2 必须等步骤1 草稿就绪 ——
  由 supervisor 一次只路由一个 agent 保证。
- **状态持续**：A 在步骤2 仍记得自己在步骤0 写的笔记；B 在步骤1 能看到
  A 的笔记和自己的笔记 —— 全程无状态丢失，且任意时刻可断点续跑。

## 2. 项目结构

```
supervisor_flow/
├── requirements.txt
└── report_flow/
    ├── state.py     # 图状态定义（reducer 决定如何累积）
    ├── agents.py    # supervisor 决策器 + 两个子 agent（真实/mock 两套实现）
    ├── graph.py     # 图拓扑：Send 并行扇出、串行路由、检查点
    └── main.py      # 入口：编译图、执行、打印状态摘要
```

## 3. 状态设计（"状态持续"的核心）

`state.py` 中所有跨步骤共享的数据都显式声明，reducer 决定合并语义：

```python
class FlowState(TypedDict):
    # ---- supervisor 编排痕迹 ----
    messages: Annotated[list[AnyMessage], operator.add]  # 决策日志，只追加
    decision: str                                        # 最新决策，覆盖
    step_done: Annotated[list[str], operator.add]        # 已完成步骤，只追加

    # ---- Agent A 的持久状态 ----
    task_a: str                                          # 派发的任务，覆盖
    notes_a: Annotated[list[str], operator.add]          # A 的笔记：步骤0写入，步骤2仍可读
    final_report: str                                    # 步骤2 终稿，覆盖

    # ---- Agent B 的持久状态 ----
    task_b: str
    notes_b: Annotated[list[str], operator.add]          # B 的笔记：步骤0写入，步骤1仍可读
    draft: str                                           # 步骤1 草稿，覆盖
```

- `Annotated[list, operator.add]`：每次 agent 返回的笔记**追加**进状态，
  多次调用之间的记忆由此累积 —— 这是"agent 状态持续"的第一层保证。
- 默认（无 reducer）的 `str` 字段为**覆盖**语义，适合单次产物。

## 4. 编排机制（graph.py）

### 4.1 并行：`Send` 扇出（fan-out）

```python
if decision == "research_parallel":
    # 两个 Send 同时派发到不同节点 —— 二者并发执行，完成后自动汇合回 supervisor
    return [
        Send("agent_a", {"task_a": TASK_RESEARCH_A}),
        Send("agent_b", {"task_b": TASK_RESEARCH_B}),
    ]
```

⚠️ **关键语义**：`Send(node, payload)` 的 payload 是**该分支节点的完整输入**，
不会自动与主状态合并（见 `langgraph/pregel/_algo.py`：PUSH 任务的输入即
`packet.arg`）。所以并行调研分支只需携带"派发的任务"即可。

### 4.2 串行：普通边路由（接棒）

```python
if decision == "write_draft":
    return "agent_b"   # 普通边：节点自动收到检查点中的完整状态
if decision == "polish":
    return "agent_a"
```

普通边（PULL 任务）的节点输入来自检查点通道，**天然携带全部累积状态**。
因此接棒时无需手动传参：

- `agent_b` 撰写草稿时直接 `state["notes_a"]` + `state["notes_b"]`；
- `agent_a` 润色终稿时直接 `state["notes_a"]`（自己步骤0 的旧笔记）+ `state["draft"]`。

agent 如何判断"这次被调是哪个步骤"？看 `step_done`：

```python
if "research_a" in done:   # 已经调研过 → 本次是串行步骤2（润色）
    ...  # 读 notes_a + draft，产出 final_report
else:                      # 首次调用 → 并行步骤0（调研）
    ...  # 读 task_a，产出 notes_a
```

### 4.3 supervisor 循环与护栏

```python
PLAN = ["research_parallel", "write_draft", "polish", "finish"]

def remaining_steps(done): ...   # research_parallel 由 research_a+research_b 共同满足

# supervisor 节点：LLM 结构化输出决策
decision = llm.with_structured_output(SupervisorDecision).invoke(prompt).next
decision = remaining_steps(done)[0]   # 护栏：无论 LLM 说什么，强制推进到下一步
```

结构化输出 + 计划护栏，双保险避免 LLM 重复决策造成死循环。

### 4.4 状态持续的第二层保证：检查点

```python
return g.compile(checkpointer=MemorySaver())
```

所有状态写入检查点（按 `thread_id` 隔离）。执行结束后
`graph.get_state(config)` 仍能读到完整中间状态；若在串行步骤之间崩溃，
可用同一 `thread_id` 从检查点续跑。

## 5. 运行

```bash
cd supervisor_flow
pip install -r requirements.txt

python -m report_flow.main            # mock 模式：无需 API Key，演示完整流程
python -m report_flow.main --real     # 真实 LLM 模式：需设置 OPENAI_API_KEY
```

### mock 模式预期输出（关键行）

```
[Supervisor] 决策: research_parallel  (已完成: [])
[02:00:32] [Agent A] 并行调研完成: 调研 LangGraph 的状态管理与检查点机制   ← 同一秒
[02:00:32] [Agent B] 并行调研完成: 调研 LangChain 的工具调用与结构化输出  ← 并发执行
[Supervisor] 决策: write_draft  (已完成: ['research_a', 'research_b'])
[02:00:33] [Agent B] 草稿完成（读取了 A 的 1 条笔记 + 自己的 1 条笔记）   ← 串行接棒，状态持续
[Supervisor] 决策: polish  (已完成: ['research_a', 'research_b', 'write_draft'])
[02:00:34] [Agent A] 润色终稿完成（读取了 1 条自己的旧笔记）              ← A 记得自己的笔记
[Supervisor] 决策: finish
```

总耗时 ≈ 3.0s = 4×0.3s（supervisor）+ 0.8s（**并行**调研）+ 0.5s + 0.5s（串行步骤）。
若并行调研改为串行，会多出 0.8s —— 时间戳和总耗时共同证明并发。

## 6. 设计要点回顾（对应需求）

| 需求 | 实现 |
|---|---|
| 主 agent 编排、派发任务 | supervisor 节点用 LLM 结构化输出决策，`task_a/task_b` 字段派发任务 |
| 步骤可并行 | 条件边返回两个 `Send`，同一 super-step 并发执行 |
| 步骤可串行 | 条件边只返回单个节点名，一次只唤醒一个 agent；前置产物在 state 中 |
| 多步任务 | supervisor 循环 + `step_done` 进度标记 + 计划护栏 |
| 两个 agent 状态持续 | reducer 累积（笔记跨调用保留）+ MemorySaver 检查点（可断点续跑） |

## 7. 扩展思路

- **更多串行步骤**：在 `PLAN` 中追加步骤名与对应 agent 分支即可，无需改拓扑。
- **更多并行分支**：`Send` 列表加一项；`remaining_steps` 加对应完成标记。
- **生产化**：把 `MemorySaver` 换成 `SqliteSaver` / `PostgresSaver`，
  supervisor 的护栏可换成 max-iterations 熔断。
