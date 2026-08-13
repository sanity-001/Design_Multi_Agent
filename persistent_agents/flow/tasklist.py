"""上游任务清单：JSON 解析 + 执行计划生成。

计划生成（plan-then-execute 的核心）：
1. **agent 分配**：每个任务分配一个子 agent —— real 模式由 LLM 自主决定，
   mock 模式用关键词规则（两者都只是"分配"，最终都要过护栏）。
2. **分批（并行/串行判断）**：Kahn 拓扑排序 —— 无依赖的任务放同一批
   （并行派发），有依赖的任务必须等前置批完成（串行接棒）。
3. **护栏**：
   - 同一批内任务两两无依赖（否则依赖会被并行破坏）；
   - 同一批内同一 agent 至多一个任务（并行唤醒同一 worker 会状态竞争，
     超出则拆批 —— 这正是"派发 agent 个数由内容决定"的硬约束）；
   - LLM 输出的批次若违反上述规则，整体回退到确定性拓扑分批。
"""
from __future__ import annotations

import json
from typing import Callable

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------

class Task(BaseModel):
    id: str
    description: str
    dependencies: list[str] = Field(default_factory=list)


class TaskList(BaseModel):
    title: str
    tasks: list[Task]


def load_tasklist(path: str) -> TaskList:
    with open(path, encoding="utf-8") as f:
        return TaskList.model_validate(json.load(f))


# ---------------------------------------------------------------------
# 确定性分批（护栏）：依赖 → 并行/串行 + agent 去重
# ---------------------------------------------------------------------

def _batch_by_topology(
    tasks: list[Task], assigned: dict[str, str]
) -> list[list[str]]:
    """Kahn 拓扑分批：每轮取所有入度 0 的任务；同批内 agent 去重（拆批）。"""
    indeg = {t.id: len(t.dependencies) for t in tasks}
    dependents: dict[str, list[str]] = {t.id: [] for t in tasks}
    for t in tasks:
        for d in t.dependencies:
            dependents[d].append(t.id)

    remaining = {t.id for t in tasks}
    batches: list[list[str]] = []
    while remaining:
        ready = sorted(t for t in remaining if indeg[t] == 0)
        if not ready:
            raise ValueError(f"任务清单存在依赖环: {remaining}")
        batch: list[str] = []
        used_agents: set[str] = set()
        leftover: list[str] = []
        for tid in ready:
            if assigned[tid] in used_agents:
                leftover.append(tid)  # 同 agent 任务拆到后续批（串行）
            else:
                used_agents.add(assigned[tid])
                batch.append(tid)
        if not batch:  # 极端情况：本轮 ready 全是同一 agent，强制先派一个
            batch = [ready[0]]
            leftover = ready[1:]
        for tid in batch:
            remaining.remove(tid)
            for dep in dependents[tid]:
                indeg[dep] -= 1
        batches.append(batch)
    return batches


def build_plan(tasklist: TaskList, assign: Callable[[Task], str]) -> list[dict]:
    """生成执行计划：批次列表 [{mode, tasks:[{id, description, dependencies, agent}]}]。

    mode: parallel（批内 >1 任务，无依赖且 agent 不同）/ serial（单任务）。
    """
    tasks_by_id = {t.id: t for t in tasklist.tasks}
    assigned = {t.id: assign(t) for t in tasklist.tasks}

    batches = _batch_by_topology(tasklist.tasks, assigned)

    plan: list[dict] = []
    for batch_ids in batches:
        batch_tasks = []
        for tid in batch_ids:
            t = tasks_by_id[tid]
            batch_tasks.append(
                {"id": t.id, "description": t.description, "dependencies": t.dependencies, "agent": assigned[tid]}
            )
        plan.append({"mode": "parallel" if len(batch_tasks) > 1 else "serial", "tasks": batch_tasks})
    return plan


# ---------------------------------------------------------------------
# 护栏：校验 LLM 自主输出的计划，不合法则回退确定性拓扑分批
# ---------------------------------------------------------------------

def validate_and_fix(
    llm_batches: list[dict], tasklist: TaskList, assign_fallback: Callable[[Task], str]
) -> list[dict]:
    """校验 LLM 计划：覆盖全任务 / 依赖先序 / 批内 agent 唯一。失败 → 回退。"""
    tasks_by_id = {t.id: t for t in tasklist.tasks}
    all_ids = set(tasks_by_id)

    seen: set[str] = set()
    ok = True
    for b in llm_batches:
        ids = [a["task_id"] for a in b.get("tasks", [])]
        if len(ids) != len(set(ids)):
            ok = False
            break
        agents = [a["agent"] for a in b.get("tasks", [])]
        if len(agents) != len(set(agents)):
            ok = False
            break
        for tid in ids:
            if tid not in all_ids or not set(tasks_by_id[tid].dependencies).issubset(seen):
                ok = False
                break
        if not ok:
            break
        seen.update(ids)
    if ok and seen == all_ids:
        # LLM 计划合法：转成标准批次结构
        return [
            {
                "mode": b.get("mode", "parallel" if len(b["tasks"]) > 1 else "serial"),
                "tasks": [
                    {
                        "id": a["task_id"],
                        "description": tasks_by_id[a["task_id"]].description,
                        "dependencies": tasks_by_id[a["task_id"]].dependencies,
                        "agent": a["agent"],
                    }
                    for a in b["tasks"]
                ],
            }
            for b in llm_batches
        ]
    # 回退：保留 LLM 的 agent 分配（若有），用拓扑分批重建
    assigned = {}
    for b in llm_batches:
        for a in b.get("tasks", []):
            if a["task_id"] in all_ids:
                assigned[a["task_id"]] = a["agent"]
    for t in tasklist.tasks:
        assigned.setdefault(t.id, assign_fallback(t))
    return build_plan(tasklist, lambda t: assigned[t.id])
