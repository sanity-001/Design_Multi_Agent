"""入口：动态编排 supervisor 流水线（JSON 任务清单驱动）。

用法::

    python -m flow.main --tasks tasks_dual.json      # 双 agent：并行调研 → 串行草稿 → 串行润色
    python -m flow.main --tasks tasks_single.json    # 单 agent：全程只唤醒 researcher
    python -m flow.main --tasks <任意清单.json> --real   # 真实 LLM 自主编排（需 OPENAI_API_KEY）

核心观察点：
- supervisor 打印的执行计划：第几批、并行/串行、每个任务派给哪个 agent
  —— 全部由任务清单内容（描述 + 依赖）推导/自主决定；
- 若清单中只有一个 agent 用得上的任务，另一个 worker 全程不被唤醒；
- worker 会话历史条数：同一 worker 跨批接棒时持续累积。
"""
from __future__ import annotations

import argparse
import time

from .graph import build_graph
from .tasklist import load_tasklist


def main() -> None:
    parser = argparse.ArgumentParser(description="JSON 任务清单驱动的 supervisor 流水线")
    parser.add_argument("--tasks", default="tasks_dual.json", help="上游任务清单 JSON 文件路径")
    parser.add_argument("--real", action="store_true", help="使用真实 LLM 自主编排（需 OPENAI_API_KEY）")
    args = parser.parse_args()

    tasklist = load_tasklist(args.tasks)
    graph = build_graph(real=args.real)

    config = {"configurable": {"thread_id": f"dynamic-{args.tasks.replace('/', '-')}"}}

    print("=" * 70)
    print(f"动态编排流水线：输入清单「{tasklist.title}」（{len(tasklist.tasks)} 个任务）")
    print("=" * 70)
    t0 = time.time()
    result = graph.invoke(
        {"tasklist": tasklist.model_dump(), "batch_index": -1}, config=config
    )
    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    print(f"流水线完成，总耗时 {elapsed:.2f}s")
    print("=" * 70)
    print("\n--- 最终交付 ---")
    print(result["final_report"])

    print("\n--- 产物表（共享工作台）---")
    for tid, text in result["results"].items():
        print(f"  {tid}: {text[:60]}…")

    # 统计实际唤醒的 agent（"派发个数由内容决定"的直接证据）
    used_agents = sorted({t["agent"] for b in result["plan"] for t in b["tasks"]})
    print(f"\n本任务实际派发的子 agent: {used_agents}")


if __name__ == "__main__":
    main()
