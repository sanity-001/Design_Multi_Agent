"""入口：运行"持久 Worker 版" supervisor 流水线（1 并行 + 2 串行）。

用法::

    python -m flow.main            # mock 模式（无需 API Key，演示完整流程）
    python -m flow.main --real     # 真实 LLM 模式（需设置 OPENAI_API_KEY）

运行日志中的"会话历史 N 条"是核心观察点：
子 agent 第二次被唤醒时，历史条数比第一次多 —— 证明每个 worker 是
独立的持久实体，其会话状态跨步骤持续，而 system prompt / 工具 / 技能
始终只有固定 1 条（编译期注入，从不重复追加）。
"""
from __future__ import annotations

import argparse
import time

from .graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="持久 Worker 版 supervisor 流水线")
    parser.add_argument("--real", action="store_true", help="使用真实 LLM（需 OPENAI_API_KEY）")
    args = parser.parse_args()

    graph = build_graph(real=args.real)

    # 父图线程 id：worker 线程在此基础上派生（{tid}:agent_a / {tid}:agent_b）
    config = {"configurable": {"thread_id": "persistent-demo"}}

    print("=" * 70)
    print("持久 Worker 流水线：两个子 agent 各有独立会话，状态持续到任务结束")
    print("=" * 70)
    t0 = time.time()
    result = graph.invoke(
        {"decision": "", "step_done": [], "task_a": "", "task_b": ""}, config=config
    )
    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    print(f"流水线完成，总耗时 {elapsed:.2f}s（含 mock 的模拟耗时）")
    print("=" * 70)
    print("\n--- 最终交付 ---")
    print(result["final_report"])

    print("\n" + "=" * 70)
    print("父图状态摘要（共享工作台）")
    print("=" * 70)
    s = graph.get_state(config).values
    print(f"已完成步骤     : {s['step_done']}")
    print(f"Agent A 笔记数 : {len(s['notes_a'])} 条")
    print(f"Agent B 笔记数 : {len(s['notes_b'])} 条")
    print(f"草稿长度       : {len(s['draft'])} 字符")
    print(f"终稿长度       : {len(s['final_report'])} 字符")


if __name__ == "__main__":
    main()
