"""父图：动态编排 supervisor + 持久 worker。

v3 的核心变化（plan-then-execute）：
- **输入**：上游 JSON 任务清单（tasklist），不再是固定 3 步流水线；
- **自主编排**：supervisor 首次唤醒时解析任务清单，生成执行计划
  （real 模式由 LLM 自主决定每个任务派给哪个 agent、哪些任务并行/
  哪些串行；mock 模式用关键词规则 + 依赖图推导），护栏（tasklist.py）
  保证计划不违反依赖、不并行唤醒同一 worker；
- **按批派发**：每批是一个 super-step —— 并行批同时唤醒多个 worker，
  串行批只唤醒一个；worker 完成写回 results 工作台；
- **数据驱动接棒**：任务的 dependencies 对应的产物自动注入任务消息。

拓扑：:

    START ──> supervisor ──> [agent_researcher, agent_writer]（并行批）
                                   │ / "agent_xxx"（串行批）
                                   ▼
                              supervisor（循环推进批次）
                                   │ finish
                                   ▼
                                finalize ──> END
"""
from __future__ import annotations

from typing import Callable, Literal

import pydantic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .state import FlowState
from .tasklist import Task, TaskList, build_plan, load_tasklist, validate_and_fix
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

# =====================================================================
# Worker 注册表：任务清单里能出现的 agent 都从这里取（决定"可派发的个数"）
# =====================================================================

AGENT_META = {
    "researcher": {
        "title": "技术调研员",
        "tools": [search_docs, fetch_wiki],
        "skill_pack": SKILL_PACK_A,
    },
    "writer": {
        "title": "文档撰写员",
        "tools": [search_docs, summarize_notes],
        "skill_pack": SKILL_PACK_B,
    },
}

# mock 模式的分配规则：命中写作类关键词 → writer，否则 → researcher
WRITER_KEYWORDS = ("撰写", "草稿", "整理", "文档", "成稿")


def _assign_by_rules(task: Task) -> str:
    return "writer" if any(k in task.description for k in WRITER_KEYWORDS) else "researcher"


# =====================================================================
# Supervisor 决策器：解析清单 → 生成计划 → 逐批推进
# =====================================================================

class AgentAssignment(pydantic.BaseModel):
    task_id: str
    agent: str = pydantic.Field(description="researcher 或 writer")


class PlanBatch(pydantic.BaseModel):
    mode: Literal["parallel", "serial"]
    tasks: list[AgentAssignment]


class PlanOutput(pydantic.BaseModel):
    batches: list[PlanBatch]


def _llm_plan_prompt(tasklist: TaskList) -> str:
    agent_desc = "\n".join(
        f"  - {name}: {meta['title']}" for name, meta in AGENT_META.items()
    )
    task_lines = "\n".join(
        f"  - {t.id}「{t.description}」依赖: {t.dependencies or '无'}"
        for t in tasklist.tasks
    )
    return (
        f"你是多智能体流水线的总编排者。任务清单：\n{task_lines}\n\n"
        f"可用子 agent：\n{agent_desc}\n\n"
        "请输出执行计划（批次列表）。规则：\n"
        "1. 每个任务必须恰好分配一个 agent；\n"
        "2. 同一批次内的任务两两不能有依赖关系（可并行）；\n"
        "3. 同一批次内同一 agent 至多一个任务；\n"
        "4. 有依赖的任务必须放在依赖任务之后的批次（串行）。\n"
        "只有一件事时批次即串行。"
    )


def make_supervisor(real: bool = False) -> Callable:
    llm_planner = None
    if real:
        llm_planner = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(
            PlanOutput
        )

    def supervisor(state: FlowState) -> dict:
        tasklist = TaskList.model_validate(state["tasklist"])

        # ---- 首次唤醒：生成执行计划（LLM 自主 or 规则 + 拓扑护栏）并派发第一批 ----
        plan = state.get("plan")
        if plan is None:
            if llm_planner is not None:
                out = llm_planner.invoke(_llm_plan_prompt(tasklist))
                llm_batches = [
                    {
                        "mode": b.mode,
                        "tasks": [{"task_id": a.task_id, "agent": a.agent} for a in b.tasks],
                    }
                    for b in out.batches
                ]
                plan = validate_and_fix(llm_batches, tasklist, _assign_by_rules)
            else:
                plan = build_plan(tasklist, _assign_by_rules)

            print(f"  └─ [Supervisor] 已解析任务清单「{tasklist.title}」（{len(tasklist.tasks)} 个任务）")
            for i, b in enumerate(plan, 1):
                who = ", ".join(f"{t['id']}→{t['agent']}" for t in b["tasks"])
                print(f"     第{i}批 [{b['mode']}] {who}")
            print("     计划由 LLM 自主编排 + 依赖图护栏校验" if llm_planner else "     计划由规则分配 + 依赖图拓扑推导")
            batch0 = plan[0]
            who = ", ".join(f"{t['id']}→{t['agent']}" for t in batch0["tasks"])
            print(f"  └─ [Supervisor] 派发第1批 [{batch0['mode']}] {who}")
            return {
                "plan": plan,
                "batch_index": 0,
                "current_batch": batch0,
                "messages": [AIMessage(content=f"派发第1批: {who}")],
            }

        # ---- 后续唤醒：本批完成后取下一批，全部完成则收尾 ----
        done = set(state.get("done_tasks", []))
        cur = state.get("current_batch") or {}
        cur_ids = {t["id"] for t in cur.get("tasks", [])}
        if cur_ids and not cur_ids.issubset(done):
            return {}  # 本批尚未完成（join 语义下不应发生，防御）

        next_idx = state["batch_index"] + 1
        if next_idx >= len(plan):
            print("  └─ [Supervisor] 全部任务完成，交付")
            return {"decision": "finish", "messages": [AIMessage(content="全部任务完成，交付")]}

        batch = plan[next_idx]
        who = ", ".join(f"{t['id']}→{t['agent']}" for t in batch["tasks"])
        print(f"  └─ [Supervisor] 派发第{next_idx + 1}批 [{batch['mode']}] {who}")
        return {
            "batch_index": next_idx,
            "current_batch": batch,
            "messages": [AIMessage(content=f"派发第{next_idx + 1}批: {who}")],
        }

    return supervisor


# =====================================================================
# 包装节点：唤醒持久 worker，按依赖注入前置产物，回收结果写回工作台
# =====================================================================

def _worker_config(parent_config: RunnableConfig, worker_key: str) -> dict:
    parent_tid = parent_config["configurable"]["thread_id"]
    return {"configurable": {"thread_id": f"{parent_tid}:{worker_key}"}}


def _build_task_message(task: dict, results: dict) -> str:
    """构造任务消息：任务描述 + 自动注入依赖任务的前置产物（数据驱动接棒）。"""
    deps_text = ""
    for dep in task.get("dependencies", []):
        if dep in results:
            deps_text += f"\n[前置任务 {dep} 的产物]\n{results[dep]}"
    return f"任务 {task['id']}：{task['description']}{deps_text}"


def make_agent_node(agent_name: str, worker: Callable, system_prompt: str) -> Callable:
    def node(state: FlowState, config: RunnableConfig) -> dict:
        batch = state.get("current_batch") or {}
        my_tasks = [t for t in batch.get("tasks", []) if t["agent"] == agent_name]
        if not my_tasks:
            return {}  # 本批未派发给该 agent（路由已保证，防御）
        wc = _worker_config(config, agent_name)
        results = state.get("results", {})

        # system prompt 只注入一次：会话历史中已有 SystemMessage 则不再注入
        existing = worker.get_state(wc).values.get("messages", [])
        has_system = any(isinstance(m, SystemMessage) for m in existing)
        for t in my_tasks:
            msg = _build_task_message(t, results)
            if not has_system:
                worker.invoke(
                    {"messages": [SystemMessage(content=system_prompt), HumanMessage(content=msg)]},
                    wc,
                )
                has_system = True
            else:
                worker.invoke({"messages": [HumanMessage(content=msg)]}, wc)

        vals = worker.get_state(wc).values
        outputs, done = {}, []
        for t in my_tasks:
            outputs[t["id"]] = vals["messages"][-1].content  # 本批最终回答
            done.append(t["id"])
            print(f"  └─ [Agent {agent_name}] 完成任务 {t['id']}（会话历史 {len(vals['messages'])} 条）")
        return {"results": outputs, "done_tasks": done}

    return node


# =====================================================================
# finalize：汇总全部产物生成最终交付
# =====================================================================

def make_finalize() -> Callable:
    def finalize(state: FlowState) -> dict:
        tasklist = state["tasklist"]
        results = state.get("results", {})
        plan = state.get("plan", [])
        lines = [f"# {tasklist['title']}", ""]
        for batch in plan:
            for t in batch["tasks"]:
                lines.append(f"## {t['id']}（{t['description']}）")
                lines.append(results.get(t["id"], "（无产物）"))
                lines.append("")
        return {"final_report": "\n".join(lines), "messages": [AIMessage(content="交付完成")]}

    return finalize


# =====================================================================
# 路由：按当前批次决定唤醒哪些 worker（并行批 → 多个节点，串行批 → 单个）
# =====================================================================

def route_from_supervisor(state: FlowState):
    if state.get("decision") == "finish":
        return "finalize"
    batch = state.get("current_batch") or {}
    tasks = batch.get("tasks", [])
    if not tasks:
        return "finalize"
    agents = sorted({t["agent"] for t in tasks})
    if len(tasks) > 1:
        # 并行批：同时唤醒多个 worker（各自线程互不干扰）
        return [f"agent_{a}" for a in agents]
    # 串行批：只唤醒一个 worker
    return f"agent_{agents[0]}"


# =====================================================================
# 构图
# =====================================================================

def build_graph(real: bool = False) -> Callable:
    """编译父图。real=False 时子 agent 用 Mock LLM（无需 API Key）。"""

    # ---- 编译持久 worker（tools / skills 编译期注入一次） ----
    workers: dict[str, Callable] = {}
    systems: dict[str, str] = {}
    for name, meta in AGENT_META.items():
        if real:
            llm = make_real_llm("gpt-4o-mini", meta["tools"])
        else:
            llm = make_mock_llm(
                f"Agent {name}·{meta['title']}",
                first_tool="search_docs",
                first_tool_args={"query": f"{name} 相关任务"},
            )
        systems[name] = build_system_prompt(meta["title"], meta["skill_pack"], meta["tools"])
        workers[name] = build_worker(llm, systems[name], meta["tools"])

    # ---- 父图 ----
    g = StateGraph(FlowState)
    g.add_node("supervisor", make_supervisor(real=real))
    for name in AGENT_META:  # 注册表驱动：可派发几个 agent 就有几个节点
        g.add_node(f"agent_{name}", make_agent_node(name, workers[name], systems[name]))
    g.add_node("finalize", make_finalize())

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_from_supervisor)
    for name in AGENT_META:
        g.add_edge(f"agent_{name}", "supervisor")  # worker 完成后回到 supervisor
    g.add_edge("finalize", END)

    return g.compile(checkpointer=MemorySaver())


def demo_plan_for(path: str) -> None:
    """命令行辅助：仅打印某任务清单的执行计划。"""
    tl = load_tasklist(path)
    for i, b in enumerate(build_plan(tl, _assign_by_rules), 1):
        who = ", ".join(f"{t['id']}→{t['agent']}" for t in b["tasks"])
        print(f"第{i}批 [{b['mode']}] {who}")
