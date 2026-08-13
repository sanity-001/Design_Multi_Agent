"""图状态定义：所有跨步骤共享的数据都放在这里，reducer 决定如何累积。

设计要点（对应"两个 agent 的状态需要持续到全部步骤完成"）：
- notes_a / notes_b 使用 operator.add 累加：agent 每次被调用产生的笔记都会追加，
  因此 agent 在"串行步骤"再次被唤醒时，仍然能看到自己在前一步写的笔记。
- draft / final_report 使用默认"覆盖"语义：串行步骤的产物只写一次。
- step_done 使用 operator.add 追加：supervisor 据此知道流程推进到哪一步。
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage


class FlowState(TypedDict):
    # ---------- supervisor（主 agent）的编排痕迹 ----------
    messages: Annotated[list[AnyMessage], operator.add]  # 决策日志（只追加）
    decision: str  # supervisor 最新决策（覆盖式）：research_parallel / write_draft / polish / finish
    step_done: Annotated[list[str], operator.add]  # 已完成步骤标记（只追加）

    # ---------- agent A（技术调研员）的持久状态 ----------
    task_a: str  # 本次派发给 A 的任务（覆盖式）
    notes_a: Annotated[list[str], operator.add]  # A 的调研笔记：步骤0写入，步骤2仍可读
    final_report: str  # 步骤2（串行2）产物：A 润色后的终稿（覆盖式）

    # ---------- agent B（文档撰写员）的持久状态 ----------
    task_b: str  # 本次派发给 B 的任务（覆盖式）
    notes_b: Annotated[list[str], operator.add]  # B 的调研笔记：步骤0写入，步骤1仍可读
    draft: str  # 步骤1（串行1）产物：B 撰写的草稿（覆盖式）
