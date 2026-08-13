"""图拓扑：supervisor 编排循环。

拓扑结构：:

    START ──> supervisor ──┬── (Send) ──> agent_a ──┐
                           │                        ├──> supervisor ──> ...
                           └── (Send) ──> agent_b ──┘

路由语义（关键）：
- 并行步骤：supervisor 决策 research_parallel 后，路由返回两个 Send，向
  agent_a / agent_b 并行扇出（fan-out）。Send 的 payload 即分支节点的输入，
  只携带"派发的任务"。两个分支都完成后自动汇合（join）回 supervisor。
- 串行步骤：write_draft 只路由到 agent_b，polish 只路由到 agent_a —— 普通边
  路由（返回节点名字符串），节点会收到检查点中的完整状态，因此接棒 agent
  能直接读到前置产物（notes / draft），天然实现"串行 + 状态持续"。
- 状态持续：MemorySaver 检查点 + reducer 累积，任意时刻可 get_state / 断点续跑。
"""
from __future__ import annotations

from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import (
    TASK_RESEARCH_A,
    TASK_RESEARCH_B,
    NodeFn,
    make_agent_a_mock,
    make_agent_a_real,
    make_agent_b_mock,
    make_agent_b_real,
    make_supervisor_mock,
    make_supervisor_real,
)
from .state import FlowState


def route_from_supervisor(state: FlowState):
    """supervisor 的出口路由：并行用 Send 扇出，串行用普通边单点路由。"""
    decision = state.get("decision", "")
    if decision == "research_parallel":
        # ---- 并行步骤：两个 Send 同时派发到不同节点，二者并发执行 ----
        return [
            Send("agent_a", {"task_a": TASK_RESEARCH_A}),
            Send("agent_b", {"task_b": TASK_RESEARCH_B}),
        ]
    if decision == "write_draft":
        # ---- 串行步骤1：只唤醒 agent_b；普通边使其拿到含 notes_a/notes_b 的完整状态 ----
        return "agent_b"
    if decision == "polish":
        # ---- 串行步骤2：只唤醒 agent_a；普通边使其拿到含 draft/notes_a 的完整状态 ----
        return "agent_a"
    # finish 或未知决策：直接结束
    return END


def build_graph(real: bool = False) -> Callable:
    """构造并编译整张图。real=False 时使用 mock 组件（无需 API Key）。"""
    supervisor: NodeFn = make_supervisor_real() if real else make_supervisor_mock()
    agent_a: NodeFn = make_agent_a_real() if real else make_agent_a_mock()
    agent_b: NodeFn = make_agent_b_real() if real else make_agent_b_mock()

    g = StateGraph(FlowState)

    g.add_node("supervisor", supervisor)
    g.add_node("agent_a", agent_a)
    g.add_node("agent_b", agent_b)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_from_supervisor)
    # agent 完成后都回到 supervisor（汇合点）：supervisor 继续编排下一串行步骤
    g.add_edge("agent_a", "supervisor")
    g.add_edge("agent_b", "supervisor")

    # MemorySaver：整条流水线的状态写入检查点，
    # 使"两个 agent 的状态持续到全部步骤完成"在进程崩溃/重启后依然成立。
    return g.compile(checkpointer=MemorySaver())
