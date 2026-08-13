"""父图（编排层）状态：只放"共享工作台"与编排轨迹。

与 v1 的关键区别：子 agent 的对话历史**不在**父图状态里 —— 每个 worker
在自己的检查点线程中维护独立会话（见 workers.py）。父状态只承载：
- supervisor 的编排轨迹（decision / step_done / 派发的任务）
- 子 agent 交付的共享产物（笔记 / 草稿 / 终稿），供串行接棒使用
"""
import operator
from typing import Annotated, TypedDict


class FlowState(TypedDict):
    # ---- supervisor 编排轨迹 ----
    decision: str  # 最新决策：research_parallel / write_draft / polish / finish
    step_done: Annotated[list[str], operator.add]  # 已完成步骤标记
    task_a: str  # 派发给 A 的任务
    task_b: str  # 派发给 B 的任务

    # ---- 共享工作台（子 agent 的交付物，串行接棒时读取） ----
    notes_a: Annotated[list[str], operator.add]  # A 调研笔记
    notes_b: Annotated[list[str], operator.add]  # B 调研笔记
    draft: str  # B 撰写的草稿
    final_report: str  # A 润色的终稿
