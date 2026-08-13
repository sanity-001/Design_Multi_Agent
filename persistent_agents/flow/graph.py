"""父图：supervisor 编排 + 唤醒持久 worker。

拓扑：:

    START ──> supervisor ──┬── ["agent_a", "agent_b"]（并行唤醒）──┐
                           │                                      ├──> supervisor ──> ...
                           └── "agent_b" / "agent_a"（串行唤醒）──┘

与 v1 的本质区别在包装节点（agent_a / agent_b）：
它们**不是 agent 本身**，只是"唤醒器" —— 用子 agent 专属的线程命名空间
（`{父线程}:agent_a`）调用持久 worker 子图，子图从自己的检查点恢复会话
后继续运行；tools / skills 早已编译进子图，无需重新注入。
"""
from __future__ import annotations

from typing import Callable

import pydantic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .state import FlowState
from .workers import (
    SKILL_PACK_A,
    SKILL_PACK_B,
    build_system_prompt,
    build_worker,
    fetch_wiki,
    make_mock_llm,
    make_real_llm,
    search_docs,
    summarize_notes,
)

# ---------------- 流水线固定计划（编排护栏） ----------------
PLAN = ["research_parallel", "write_draft", "polish", "finish"]

TASK_RESEARCH_A = "调研 LangGraph 的状态管理与检查点机制"
TASK_RESEARCH_B = "调研 LangChain 的工具调用与结构化输出"


def remaining_steps(done: set[str]) -> list[str]:
    """返回计划中尚未满足的步骤。research_parallel 由两个子标记共同满足。"""
    todo: list[str] = []
    if not {"research_a", "research_b"} <= done:
        todo.append("research_parallel")
    if "write_draft" not in done:
        todo.append("write_draft")
    if "polish" not in done:
        todo.append("polish")
    if not todo:
        todo.append("finish")
    return todo


# =====================================================================
# Supervisor（主 agent / 总编排者）
# =====================================================================

class SupervisorDecision(pydantic.BaseModel):
    """supervisor 的结构化输出：只允许从固定计划中选择下一步。"""

    next: str = pydantic.Field(description="下一步，必须是计划中第一个未完成的步骤")


def _supervisor_prompt(done: list[str]) -> str:
    todo = remaining_steps(set(done))
    return (
        "你是多智能体报告流水线的总编排者（supervisor）。流水线固定为三步：\n"
        "  1. research_parallel —— 并行派发 agent_a、agent_b 各自调研；\n"
        "  2. write_draft      —— 派 agent_b 基于双方笔记撰写草稿（串行，须在步骤1之后）；\n"
        "  3. polish           —— 派 agent_a 基于草稿与其笔记润色终稿（串行，须在步骤2之后）；\n"
        "  4. finish           —— 全部完成后交付。\n"
        f"已完成：{done or '无'}；\n"
        f"请只输出下一步骤，从 {todo} 中选择。"
    )


def make_supervisor(real: bool = False) -> Callable:
    """real=True 时用 LLM 结构化输出决策；否则按计划顺序推进（等价于理想 LLM）。"""
    structured = None
    if real:
        structured = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(
            SupervisorDecision
        )

    def supervisor(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        if structured is not None:
            decision = structured.invoke(_supervisor_prompt(done)).next
        else:
            decision = remaining_steps(set(done))[0]
        import time

        time.sleep(0.3)
        print(f"  └─ [Supervisor] 决策: {decision}  (已完成: {done})")
        return {
            "decision": decision,
            "task_a": TASK_RESEARCH_A,
            "task_b": TASK_RESEARCH_B,
        }

    return supervisor


# =====================================================================
# 唤醒包装节点：负责把任务喂给持久 worker，并回收其产物
# =====================================================================

def _worker_config(parent_config: RunnableConfig, worker_key: str) -> dict:
    parent_tid = parent_config["configurable"]["thread_id"]
    return {"configurable": {"thread_id": f"{parent_tid}:{worker_key}"}}


def _wake(worker: Callable, wc: dict, text: str, system_prompt: str | None = None) -> dict:
    """唤醒 worker：首次调用带上 system prompt（固定一次），之后只追加新任务消息。"""
    if system_prompt is not None:
        worker.invoke(
            {"messages": [SystemMessage(content=system_prompt), HumanMessage(content=text)]},
            wc,
        )
    else:
        worker.invoke({"messages": [HumanMessage(content=text)]}, wc)
    return worker.get_state(wc).values


def make_agent_a(worker: Callable, system_prompt: str) -> Callable:
    def node(state: FlowState, config: RunnableConfig) -> dict:
        wc = _worker_config(config, "agent_a")
        done = list(state.get("step_done", []))
        if "research_a" in done:
            # ---- 串行步骤2：再次唤醒同一个 A worker（其会话历史自动带回步骤0 的记忆）----
            print("  └─ [Agent A] 唤醒（第 2 次：润色接棒）")
            vals = _wake(
                worker, wc,
                f"请基于以下草稿润色成终稿（延续你此前的调研结论）：\n{state.get('draft', '')}",
            )
            final_report = vals["messages"][-1].content
            print(f"  └─ [Agent A] 润色终稿完成（会话历史共 {len(vals['messages'])} 条）")
            return {"final_report": final_report, "step_done": ["polish"]}
        # ---- 并行步骤0：首次唤醒 A worker ----
        print("  └─ [Agent A] 唤醒（第 1 次：并行调研）")
        vals = _wake(worker, wc, state.get("task_a", ""), system_prompt)
        note = vals["messages"][-1].content
        print(f"  └─ [Agent A] 并行调研完成（会话历史共 {len(vals['messages'])} 条）")
        return {"notes_a": [note], "step_done": ["research_a"]}

    return node


def make_agent_b(worker: Callable, system_prompt: str) -> Callable:
    def node(state: FlowState, config: RunnableConfig) -> dict:
        wc = _worker_config(config, "agent_b")
        done = list(state.get("step_done", []))
        if "research_b" in done:
            # ---- 串行步骤1：再次唤醒同一个 B worker，喂入 A 的笔记 ----
            print("  └─ [Agent B] 唤醒（第 2 次：撰写草稿接棒）")
            notes_a = "；".join(state.get("notes_a", []))
            notes_b = "；".join(state.get("notes_b", []))
            vals = _wake(
                worker, wc,
                f"请基于双方笔记撰写报告草稿。\nA 的笔记：{notes_a}\n你自己的笔记：{notes_b}",
            )
            draft = vals["messages"][-1].content
            print(f"  └─ [Agent B] 草稿完成（会话历史共 {len(vals['messages'])} 条）")
            return {"draft": draft, "step_done": ["write_draft"]}
        # ---- 并行步骤0：首次唤醒 B worker ----
        print("  └─ [Agent B] 唤醒（第 1 次：并行调研）")
        vals = _wake(worker, wc, state.get("task_b", ""), system_prompt)
        note = vals["messages"][-1].content
        print(f"  └─ [Agent B] 并行调研完成（会话历史共 {len(vals['messages'])} 条）")
        return {"notes_b": [note], "step_done": ["research_b"]}

    return node


# =====================================================================
# 路由：并行用节点列表扇出，串行用单节点名
# =====================================================================

def route_from_supervisor(state: FlowState):
    decision = state.get("decision", "")
    if decision == "research_parallel":
        # 并行唤醒两个持久 worker（同一 super-step，各自线程互不干扰）
        return ["agent_a", "agent_b"]
    if decision == "write_draft":
        return "agent_b"  # 串行：只唤醒 B
    if decision == "polish":
        return "agent_a"  # 串行：只唤醒 A
    return END


# =====================================================================
# 构图
# =====================================================================

def build_graph(real: bool = False) -> Callable:
    """编译父图。real=False 时子 agent 用 Mock LLM（无需 API Key）。"""

    # ---- 编译两个持久 worker（tools / skills 在此注入一次） ----
    if real:
        worker_a_llm = make_real_llm("gpt-4o-mini", [search_docs, fetch_wiki])
        worker_b_llm = make_real_llm("gpt-4o-mini", [search_docs, summarize_notes])
    else:
        worker_a_llm = make_mock_llm(
            "Agent A·技术调研员",
            first_tool="search_docs",
            first_tool_args={"query": "LangGraph 状态与检查点"},
        )
        worker_b_llm = make_mock_llm(
            "Agent B·文档撰写员",
            first_tool="search_docs",
            first_tool_args={"query": "LangChain 工具调用"},
        )

    system_a = build_system_prompt("技术调研员", SKILL_PACK_A, [search_docs, fetch_wiki])
    system_b = build_system_prompt("文档撰写员", SKILL_PACK_B, [search_docs, summarize_notes])

    worker_a = build_worker(worker_a_llm, system_a, [search_docs, fetch_wiki])
    worker_b = build_worker(worker_b_llm, system_b, [search_docs, summarize_notes])

    # ---- 父图 ----
    g = StateGraph(FlowState)
    g.add_node("supervisor", make_supervisor(real=real))
    g.add_node("agent_a", make_agent_a(worker_a, system_a))
    g.add_node("agent_b", make_agent_b(worker_b, system_b))

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_from_supervisor)
    g.add_edge("agent_a", "supervisor")
    g.add_edge("agent_b", "supervisor")

    return g.compile(checkpointer=MemorySaver())
