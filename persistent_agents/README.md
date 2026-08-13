# 动态编排版 Supervisor 流水线（LangGraph + LangChain）

v3：**上游 JSON 任务清单驱动**。supervisor 解析清单后自主编排——
根据任务内容决定派发几个子 agent、判断每批并行还是串行——然后按批派发
给持久 worker（每个 worker 是独立编译的 ReAct 子图，tools / skills
编译期注入一次，运行时只唤醒）。

```
tasks_dual.json ──▶ supervisor ──(解析清单 + 生成执行计划)──▶ 按批派发 ──▶ 持久 worker
  (JSON 输入)          │ LLM 自主分配 agent / 判断并行串行       │            (researcher / writer)
                       │ 依赖图护栏校验                           │
                       └─────────────────────────────────────────┘
                                  results 工作台（按任务 id 索引）
```

## 1. 输入：上游任务清单 JSON

```json
{
  "title": "多智能体技术调研报告",
  "tasks": [
    {"id": "t1", "description": "调研 LangGraph 的状态管理与检查点机制", "dependencies": []},
    {"id": "t2", "description": "调研 LangChain 的工具调用与结构化输出并整理为素材", "dependencies": []},
    {"id": "t3", "description": "基于双方调研笔记撰写报告草稿", "dependencies": ["t1", "t2"]},
    {"id": "t4", "description": "对初稿补充技术细节并润色成终稿", "dependencies": ["t3"]}
  ]
}
```

`dependencies` 是唯一需要上游给出的约束；**派发几个 agent、并行还是
串行，都由 supervisor 自主决定**。

## 2. 编排机制（plan-then-execute）

### 2.1 生成执行计划（supervisor 首次唤醒）

- **real 模式**：LLM 结构化输出完整计划（每批 mode + 任务→agent 分配），
  prompt 中明确约束：同批任务两两无依赖、同批同 agent 至多一个任务、
  依赖任务必须在前置批次。
- **mock 模式**：关键词规则分配 agent（写作类 → writer，其余 → researcher）
  + Kahn 拓扑排序分批 —— 逻辑等价于理想 LLM。

### 2.2 护栏（tasklist.py，两种模式共用）

1. **拓扑分批**：无依赖的任务同批（→ 并行派发）；有依赖的必须等前置批
   完成（→ 串行接棒）；依赖环直接报错。
2. **同 agent 拆批**：同一批内同一 agent 至多一个任务（并行唤醒同一
   worker 的同一线程会状态竞争），超出的任务自动拆到后续批 ——
   这就是"派发 agent 个数由内容决定"的硬约束。
3. **LLM 计划校验**：LLM 自主输出的计划若违反上述规则（漏任务、依赖
   顺序错、同批同 agent），整体回退到确定性拓扑分批，仅保留 LLM 的
   agent 分配。

### 2.3 按批派发（图运行时）

```
批1 [parallel] t1→researcher, t2→writer   → 路由返回两个节点，并行唤醒
批2 [serial]   t3→writer                  → 路由返回单个节点，只唤醒 writer
批3 [serial]   t4→researcher              → 只唤醒 researcher
完成 → finalize 汇总交付
```

- 并行批：`route_from_supervisor` 返回节点名列表，两个 worker 在同一
  super-step 并发运行（各自线程互不干扰）；
- 串行批：只返回一个节点名，被唤醒的 worker 带着自己之前的完整会话接棒。

### 2.4 数据驱动接棒（共享工作台升级）

工作台从"命名键"（notes_a/draft）升级为**按任务 id 索引的产物表**
`results: {task_id: 文本}`。包装节点构造任务消息时自动注入依赖产物：

```python
# graph.py _build_task_message
for dep in task["dependencies"]:
    deps_text += f"\n[前置任务 {dep} 的产物]\n{results[dep]}"
```

t3 的任务消息自动包含 t1、t2 的产物，t4 自动包含 t3 的产物——
接棒完全由 `dependencies` 字段驱动，无需任何硬编码。

## 3. 三个示例清单（同一套代码，三种编排形态）

| 清单 | 任务 | 计划（mock 规则） | 实际唤醒 |
|---|---|---|---|
| `tasks_dual.json` | 4 任务（调研×2 → 草稿 → 润色） | 批1 并行 → 批2 串行 → 批3 串行 | researcher + writer |
| `tasks_parallel.json` | 2 任务（无依赖） | 批1 并行（一波完成） | researcher + writer |
| `tasks_single.json` | 2 任务（调研 → 总结） | 批1 串行 → 批2 串行 | **仅 researcher**（writer 全程不唤醒） |

## 4. 运行

```bash
cd persistent_agents
pip install -r requirements.txt

python -m flow.main --tasks tasks_dual.json      # mock：规则分配 + 拓扑推导
python -m flow.main --tasks tasks_parallel.json
python -m flow.main --tasks tasks_single.json
python -m flow.main --tasks tasks_dual.json --real   # LLM 自主编排（需 OPENAI_API_KEY）
```

### 预期输出（tasks_dual.json，关键行）

```
[Supervisor] 已解析任务清单「多智能体技术调研报告」（4 个任务）
    第1批 [parallel] t1→researcher, t2→writer     ← 无依赖 → 并行
    第2批 [serial]   t3→writer                    ← 依赖 t1,t2 → 串行接棒
    第3批 [serial]   t4→researcher
[Supervisor] 派发第1批 [parallel] t1→researcher, t2→writer
  [Agent researcher 会话] 模型上下文 2 条（system 固定 1 条 + 历史 1 条）
  [Agent writer 会话]     模型上下文 2 条（system 固定 1 条 + 历史 1 条）  ← 并行
[Supervisor] 派发第2批 [serial] t3→writer
  [Agent writer 会话]     模型上下文 6 条（system 固定 1 条 + 历史 5 条）  ← 会话持续
[Supervisor] 派发第3批 [serial] t4→researcher
  [Agent researcher 会话] 模型上下文 6 条（system 固定 1 条 + 历史 5 条）
[Supervisor] 全部任务完成，交付
本任务实际派发的子 agent: ['researcher', 'writer']
```

## 5. 代码结构

```
persistent_agents/
├── tasks_dual.json / tasks_parallel.json / tasks_single.json   # 上游任务清单
└── flow/
    ├── tasklist.py   # JSON 模型 + 拓扑分批 + LLM 计划护栏
    ├── state.py      # 父图状态（plan 游标 + results 工作台 + 编排日志）
    ├── graph.py      # supervisor（LLM/规则计划）+ 按批路由 + 包装节点 + finalize
    ├── workers.py    # 持久 worker 子图（ReAct + 独立 checkpointer + 技能/工具）
    └── main.py       # 入口：--tasks <json> --real
```

## 6. 与 v1 / v2 的演进关系

| 版本 | 编排 | 子 agent 形态 | 适用 |
|---|---|---|---|
| v1（`supervisor_flow/`） | 固定 3 步（1 并行 + 2 串行） | 无状态图节点 | 演示 supervisor 循环与 Send |
| v2 | 固定 3 步 | 持久 ReAct 子图（独立会话） | 演示"agent 保持独立状态" |
| **v3（本目录）** | **JSON 清单驱动，自主决定 agent 个数与并行/串行** | 持久 ReAct 子图（注册表驱动） | 生产形态：plan-then-execute |

## 7. 生产化清单

- 上游清单可来自文件、消息队列或用户输入；`load_tasklist` 只做校验解析。
- LLM 自主编排已带护栏回退；生产环境再加"最大批次/迭代熔断 + 计划重试"。
- worker 注册表（`AGENT_META`）即"可派发能力目录"，新增子 agent 只需
  在注册表加一行（名称 + 角色 + 工具 + 技能包），路由与构图自动扩展。
- 长期记忆：跨任务清单的关键结论可写入 `BaseStore`，supervisor 计划时注入。
