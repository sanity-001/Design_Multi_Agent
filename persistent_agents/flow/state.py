"""父图（编排层）状态：上游任务清单 + 执行计划 + 共享工作台。

与 v2 的关系：
- worker 会话仍留在子图自己的检查点线程里（见 workers.py），不进父状态；
- 共享工作台升级为**按任务 id 索引的产物表 results**：{task_id: 产物文本}，
  串行接棒时由包装节点按任务的 dependencies 字段自动注入对应产物
  —— 接棒完全数据驱动，不再硬编码 notes_a/draft 这类键名；
- 编排轨迹升级为 plan（批次列表）+ batch_index（当前批次游标）。
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage


def merge_results(a: dict, b: dict) -> dict:
    """results 的合并 reducer：按任务 id 覆盖式合并（后写覆盖先写）。"""
    return {**a, **b}


class FlowState(TypedDict):
    # ---- 上游输入 ----
    tasklist: dict  # JSON 任务清单（解析后）：{title, tasks:[{id, description, dependencies}]}

    # ---- 执行计划与游标（supervisor 生成） ----
    plan: list[dict]  # [{mode: parallel|serial, tasks:[{id, description, dependencies, agent}]}]
    batch_index: int  # 当前批次下标，-1 = 尚未派发
    current_batch: dict  # 本批派发的批次（plan[batch_index]）
    decision: str  # 编排信号：finish 表示全部完成

    # ---- 共享工作台 ----
    results: Annotated[dict, merge_results]  # 任务产物表 {task_id: 文本}
    done_tasks: Annotated[list[str], operator.add]  # 已完成任务 id

    # ---- 编排日志 ----
    messages: Annotated[list[AnyMessage], operator.add]

    # ---- 最终交付 ----
    final_report: str
