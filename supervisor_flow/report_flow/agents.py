"""Supervisor 决策器 + 两个子 agent。

每个组件都是 `callable(state) -> dict` 形式的图节点，返回 dict 会被 reducer
合并回图状态 —— 这正是"状态持续"的机制。

重要语义（LangGraph）：
- 并行步骤（Send 扇出）：`Send(node, payload)` 的 payload 就是该分支节点的
  完整输入状态，不会自动与主状态合并。所以并行调研分支只需要携带"派发的任务"。
- 串行步骤（普通边路由）：节点自动收到检查点中的完整状态 —— 因此接棒时
  agent 天然能看到自己之前的笔记和对方的产物，无需手动传递。

真实模式走 LLM；mock 模式用固定逻辑生成内容，便于无 API Key 时演示完整流程。
"""
from __future__ import annotations

import time
from typing import Callable

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .state import FlowState

# ---------------- 流水线固定计划（supervisor 的编排护栏） ----------------
PLAN = ["research_parallel", "write_draft", "polish", "finish"]

TASK_RESEARCH_A = "调研 LangGraph 的状态管理与检查点机制"
TASK_RESEARCH_B = "调研 LangChain 的工具调用与结构化输出"

NodeFn = Callable[[FlowState], dict]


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


def _next_undone(done: list[str]) -> str:
    """护栏：无论 LLM 说什么，都推进到计划中第一个未满足的步骤。"""
    return remaining_steps(set(done))[0]


def _ts() -> str:
    return time.strftime("%H:%M:%S")


# =====================================================================
# Supervisor（主 agent / 总编排者）
# =====================================================================

class SupervisorDecision(BaseModel):
    """supervisor 的结构化输出：只允许从固定计划中选择下一步。"""

    next: str = Field(description="下一步，必须是计划中第一个未完成的步骤")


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


def make_supervisor_real(model: ChatOpenAI | None = None) -> NodeFn:
    """真实 supervisor：LLM 结构化输出决策。"""
    llm = model or ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured = llm.with_structured_output(SupervisorDecision)

    def supervisor(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        decision = structured.invoke(_supervisor_prompt(done)).next
        # 护栏：LLM 可能给出已完成或非法的步骤，强制纠偏到计划中的下一步
        decision = _next_undone(done)
        time.sleep(0.3)  # 让运行日志更易读
        print(f"  └─ [Supervisor] 决策: {decision}  (已完成: {done})")
        return {
            "decision": decision,
            # 派发任务：并行调研时给两个子 agent 分别布置题目
            "task_a": TASK_RESEARCH_A,
            "task_b": TASK_RESEARCH_B,
            "messages": [AIMessage(content=f"编排决策: {decision}")],
        }

    return supervisor


def make_supervisor_mock() -> NodeFn:
    """mock supervisor：按固定计划依次推进，逻辑等价于理想 LLM。"""

    def supervisor(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        decision = _next_undone(done)
        time.sleep(0.3)
        print(f"  └─ [Supervisor] 决策: {decision}  (已完成: {done})")
        return {
            "decision": decision,
            "task_a": TASK_RESEARCH_A,
            "task_b": TASK_RESEARCH_B,
            "messages": [AIMessage(content=f"编排决策: {decision}")],
        }

    return supervisor


# =====================================================================
# Agent A：技术调研员（步骤0 调研 / 步骤2 润色终稿 —— 被调用两次）
# 角色判断依据：step_done 中已有 research_a 标记 → 本次调用是润色（接棒）
# =====================================================================

def make_agent_a_real(model: ChatOpenAI | None = None) -> NodeFn:
    llm = model or ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    def agent_a(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        if "research_a" in done:
            # ---- 串行步骤2：接棒润色。状态里自动带着：自己的笔记(notes_a) + B 的草稿(draft) ----
            draft = state.get("draft", "")
            notes = state.get("notes_a", [])
            prompt = (
                "你是技术调研员。请基于 B 的草稿与你自己此前的调研笔记，补充技术细节"
                "并润色成终稿。\n你的笔记：\n" + "\n".join(f"- {n}" for n in notes)
                + f"\nB 的草稿：\n{draft}"
            )
            final_report = llm.invoke(prompt).content
            print(f"  └─ [Agent A] 润色终稿完成（读取了 {len(notes)} 条自己的旧笔记）")
            return {"final_report": final_report, "step_done": ["polish"]}
        # ---- 并行步骤0：调研（与 agent_b 同时执行）----
        task = state.get("task_a", "")
        notes = llm.invoke(
            "你是技术调研员，请就以下主题输出 2~3 条简洁调研笔记：\n" + task
        ).content
        print(f"  └─ [Agent A] 并行调研完成: {task}")
        return {"notes_a": [notes], "step_done": ["research_a"]}

    return agent_a


def make_agent_a_mock() -> NodeFn:
    """mock A：内容固定，但会统计自己读到的旧笔记数量以证明状态持续。"""

    def agent_a(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        if "research_a" in done:
            time.sleep(0.5)  # 模拟润色耗时
            draft = state.get("draft", "")
            notes = state.get("notes_a", [])
            final_report = (
                f"[终稿] 基于 {len(notes)} 条 A 笔记与 B 草稿润色完成。\n"
                f"草稿摘要: {draft[:60]}…\nA 笔记: " + " | ".join(notes)
            )
            print(f"  └─ [{_ts()}] [Agent A] 润色终稿完成（读取了 {len(notes)} 条自己的旧笔记）")
            return {"final_report": final_report, "step_done": ["polish"]}
        time.sleep(0.8)  # 模拟调研耗时 —— 并行执行时两个 0.8s 只占 0.8s
        task = state.get("task_a", "")
        print(f"  └─ [{_ts()}] [Agent A] 并行调研完成: {task}")
        return {"notes_a": [f"A调研笔记: {task} 的关键结论…"], "step_done": ["research_a"]}

    return agent_a


# =====================================================================
# Agent B：文档撰写员（步骤0 调研 / 步骤1 撰写草稿 —— 被调用两次）
# 角色判断依据：step_done 中已有 research_b 标记 → 本次调用是撰写草稿（接棒）
# =====================================================================

def make_agent_b_real(model: ChatOpenAI | None = None) -> NodeFn:
    llm = model or ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    def agent_b(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        if "research_b" in done:
            # ---- 串行步骤1：接棒撰写草稿。状态里自动带着：A 的笔记(notes_a) + 自己的笔记(notes_b) ----
            notes_a = state.get("notes_a", [])
            notes_b = state.get("notes_b", [])
            prompt = (
                "你是文档撰写员。请基于双方调研笔记撰写报告草稿。\n"
                "A 的笔记：\n" + "\n".join(f"- {n}" for n in notes_a)
                + "\n你自己的笔记：\n" + "\n".join(f"- {n}" for n in notes_b)
            )
            draft = llm.invoke(prompt).content
            print(
                f"  └─ [Agent B] 草稿完成（读取了 A 的 {len(notes_a)} 条笔记"
                f" + 自己的 {len(notes_b)} 条笔记）"
            )
            return {"draft": draft, "step_done": ["write_draft"]}
        # ---- 并行步骤0：调研 ----
        task = state.get("task_b", "")
        notes = llm.invoke(
            "你是文档撰写员，请就以下主题输出 2~3 条简洁调研笔记：\n" + task
        ).content
        print(f"  └─ [Agent B] 并行调研完成: {task}")
        return {"notes_b": [notes], "step_done": ["research_b"]}

    return agent_b


def make_agent_b_mock() -> NodeFn:
    def agent_b(state: FlowState) -> dict:
        done = list(state.get("step_done", []))
        if "research_b" in done:
            time.sleep(0.5)  # 模拟撰写耗时
            notes_a = state.get("notes_a", [])
            notes_b = state.get("notes_b", [])
            draft = (
                f"[草稿] 综合 A 的 {len(notes_a)} 条笔记与 B 的 {len(notes_b)} 条笔记撰写。\n"
                f"A 笔记: " + " | ".join(notes_a) + f"\nB 笔记: " + " | ".join(notes_b)
            )
            print(
                f"  └─ [{_ts()}] [Agent B] 草稿完成（读取了 A 的 {len(notes_a)} 条笔记"
                f" + 自己的 {len(notes_b)} 条笔记）"
            )
            return {"draft": draft, "step_done": ["write_draft"]}
        time.sleep(0.8)  # 模拟调研耗时 —— 与 Agent A 并发
        task = state.get("task_b", "")
        print(f"  └─ [{_ts()}] [Agent B] 并行调研完成: {task}")
        return {"notes_b": [f"B调研笔记: {task} 的要点…"], "step_done": ["research_b"]}

    return agent_b
