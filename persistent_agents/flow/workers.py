"""持久 Worker 子 agent：每个子 agent 是一个独立编译的 ReAct 子图。

核心思想（对应"子 agent 保持独立状态，而不是作为一个节点"）：
- **编译期注入一次**：角色的 system prompt（含技能包）、工具定义在 build_worker()
  时固定进子图结构，父图状态里永远不存这些内容 —— 不存在"每步重新拼一遍"。
- **运行期只唤醒**：父图节点通过 `worker.invoke(input, {"configurable":
  {"thread_id": ...}})` 唤醒子图。子图用自己的 checkpointer 恢复上一次的
  完整会话（messages），继续追加新任务继续跑，内部可自由进行多轮
  工具调用（ReAct 循环）。
- **会话隔离**：每个 worker 一个线程命名空间（thread_id），互不干扰，
  同时各自跨父图步骤持续 —— 直到整个任务结束。

真实模式用 ChatOpenAI；mock 模式用 MockWorkerLLM 模拟"带历史感知的模型"，
其打印的上下文条数直接证明：第二次被唤醒时，子 agent 仍带着第一次的会话。
"""
from __future__ import annotations

import time
from typing import Annotated, Callable, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# =====================================================================
# 工具（一次定义，编译进 worker 子图；子图内可多轮自由调用）
# =====================================================================

@tool
def search_docs(query: str) -> str:
    """检索内部文档库，返回与查询相关的资料片段。"""
    time.sleep(0.3)  # 模拟检索耗时
    return f"[文档库] 关于「{query}」的资料：官方文档章节 3.2、社区最佳实践若干条……"


@tool
def fetch_wiki(topic: str) -> str:
    """从团队 Wiki 获取指定主题的规范与经验。"""
    time.sleep(0.3)
    return f"[Wiki] 「{topic}」的团队规范：先评审后落地、示例必须可运行……"


@tool
def summarize_notes(notes: str) -> str:
    """把零散笔记整理成结构化摘要。"""
    time.sleep(0.3)
    return f"[摘要] {notes}"


# =====================================================================
# 技能包：随 system prompt 一次性注入 worker（生产环境可来自技能库动态组装）
# =====================================================================

SKILL_PACK_A = (
    "技能包（调研方法论）：\n"
    "  1. 先查机制原理，再查实践案例；\n"
    "  2. 每条笔记注明来源；\n"
    "  3. 结论必须可复现。"
)

SKILL_PACK_B = (
    "技能包（文档规范）：\n"
    "  1. 报告按 背景-方法-结论 结构组织；\n"
    "  2. 术语统一、避免口语化；\n"
    "  3. 引用来源必须标注。"
)


def build_system_prompt(role: str, skill_pack: str, tools: list) -> str:
    tool_lines = "\n".join(f"  - {t.name}: {t.description}" for t in tools)
    return (
        f"你是{role}。你拥有以下工具：\n{tool_lines}\n\n"
        f"{skill_pack}\n\n"
        "先调用工具获取信息，再给出最终回答。"
    )


# =====================================================================
# Worker 子图：带自身消息历史的 ReAct 循环
# =====================================================================

class WorkerState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # 该 worker 的专属会话


def build_worker(llm, system_prompt: str, tools: list) -> Callable:
    """编译一个持久的 ReAct worker 子图（自带 checkpointer 与消息通道）。"""
    tool_map = {t.name: t for t in tools}

    def call_model(state: WorkerState) -> dict:
        resp = llm.invoke(state["messages"])
        return {"messages": [resp]}

    def call_tools(state: WorkerState) -> dict:
        last = state["messages"][-1]
        out = []
        for tc in last.tool_calls:
            fn = tool_map[tc["name"]]
            result = fn.invoke(tc["args"]) if hasattr(fn, "invoke") else fn(**tc["args"])
            out.append(ToolMessage(content=str(result), tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out}

    def should_continue(state: WorkerState):
        # 模型还想调工具 → 继续循环；否则本轮结束（产出最终回答）
        return "call_tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(WorkerState)
    g.add_node("call_model", call_model)
    g.add_node("call_tools", call_tools)
    g.add_edge(START, "call_model")
    g.add_conditional_edges("call_model", should_continue)
    g.add_edge("call_tools", "call_model")

    # 独立 checkpointer：该 worker 的会话按 thread_id 持久化，
    # 跨父图步骤持续，且与其他 worker 完全隔离
    return g.compile(checkpointer=MemorySaver())


# =====================================================================
# Mock LLM：模拟"带会话感知的模型"——打印每次收到的上下文条数，
# 直观证明同一 worker 跨步骤唤醒时历史仍在累积（system 始终只有 1 条）
# =====================================================================

class MockWorkerLLM:
    def __init__(
        self,
        name: str,
        first_tool: str,
        first_tool_args: dict,
    ):
        self.name = name
        self.first_tool = first_tool
        self.first_tool_args = first_tool_args

    def invoke(self, messages: list[AnyMessage]) -> AIMessage:
        time.sleep(0.4)  # 模拟模型推理耗时
        last = messages[-1]
        if isinstance(last, ToolMessage):
            # 第二轮：拿到工具结果，产出最终回答。
            # 引用最近的 HumanMessage（当前任务），模拟"带上下文的生成"。
            task_text = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            )
            return AIMessage(
                content=(
                    f"【任务「{task_text[:20]}…」】\n"
                    f"依据工具结果：{last.content[:50]}…\n"
                    f"→ 已完成（{self.name}）"
                )
            )
        # 第一轮：先调工具（并展示当前会话规模）
        n_sys = sum(1 for m in messages if isinstance(m, SystemMessage))
        print(
            f"    [{self.name} 会话] 模型上下文 {len(messages)} 条"
            f"（system 固定 {n_sys} 条 + 历史 {len(messages) - n_sys} 条）→ 调工具 {self.first_tool}"
        )
        return AIMessage(
            content="",
            tool_calls=[{"name": self.first_tool, "args": self.first_tool_args, "id": "call_1", "type": "tool_call"}],
        )

    def bind_tools(self, tools):  # 接口兼容真实模型
        return self


def make_mock_llm(name: str, first_tool: str, first_tool_args: dict) -> MockWorkerLLM:
    return MockWorkerLLM(name, first_tool, first_tool_args)


def make_real_llm(model_name: str, tools: list) -> ChatOpenAI:
    return ChatOpenAI(model=model_name, temperature=0.3).bind_tools(tools)
