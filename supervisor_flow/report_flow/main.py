"""入口：运行"技术调研报告流水线"（supervisor + 2 子 agent，1 并行 + 2 串行步骤）。

用法::

    python -m report_flow.main            # mock 模式（无需 API Key，演示完整流程）
    python -m report_flow.main --real     # 真实 LLM 模式（需设置 OPENAI_API_KEY）

运行结束后会打印图状态摘要，展示两个 agent 的状态如何跨步骤持续。
"""
from __future__ import annotations

import argparse
import time

from langchain_core.messages import HumanMessage

from .graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="supervisor 多 agent 流水线演示")
    parser.add_argument("--real", action="store_true", help="使用真实 LLM（需 OPENAI_API_KEY）")
    args = parser.parse_args()

    graph = build_graph(real=args.real)

    # thread_id：同一个线程内的状态被检查点保存，可用于断点续跑 / 回放
    config = {"configurable": {"thread_id": "report-flow-demo"}}

    print("=" * 64)
    print("流水线启动：技术调研报告（步骤0 并行 → 步骤1 串行 → 步骤2 串行）")
    print("=" * 64)
    t0 = time.time()
    result = graph.invoke(
        {"messages": [HumanMessage(content="开始生产报告")]}, config=config
    )
    elapsed = time.time() - t0

    print("\n" + "=" * 64)
    print(f"流水线完成，总耗时 {elapsed:.2f}s（mock 模式下含人为 sleep 模拟）")
    print("=" * 64)
    print("\n--- 最终交付（supervisor 汇总）---")
    print(result["final_report"])

    # 展示检查点中的完整状态：证明两个 agent 的中间状态持续到了流程结束
    print("\n" + "=" * 64)
    print("图状态摘要（来自检查点，thread_id=report-flow-demo）")
    print("=" * 64)
    snapshot = graph.get_state(config)
    s = snapshot.values
    print(f"已完成步骤     : {s.get('step_done')}")
    print(f"Agent A 笔记数 : {len(s.get('notes_a', []))} 条")
    print(f"Agent B 笔记数 : {len(s.get('notes_b', []))} 条")
    print(f"草稿长度       : {len(s.get('draft', ''))} 字符")
    print(f"终稿长度       : {len(s.get('final_report', ''))} 字符")


if __name__ == "__main__":
    main()
