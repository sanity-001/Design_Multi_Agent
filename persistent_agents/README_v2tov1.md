# 持久 Worker 版 Supervisor 流水线（LangGraph + LangChain）

针对 v1（`supervisor_flow/`）"无状态节点"形态的**生产级重构**：子 agent 不再是
每次现拼 prompt 的图节点函数，而是**独立的持久执行单元**——每个子 agent 是
一个编译好的 ReAct 子图，拥有自己的会话检查点与线程命名空间，
tools / skills 编译期注入一次，运行时 supervisor 只负责"唤醒"。

## 1. 为什么 v1 不可落地（问题重述）

v1 中 agent = 无状态节点函数，每次被路由到都要：
- 从图状态现拼 system prompt（角色 + 技能说明）；
- 重新注入全部工具定义与技能文档。

生产级 agent 的 prompt 往往包含数十个工具 schema 和大量技能文档，
"每执行一步全部重注入"意味着：

1. **重复劳动**：同一份技能/工具描述在状态中被反复拷贝、在每次 LLM 请求中重复发送；
2. **token 浪费**：prompt 前缀越长，重复注入的代价越高；
3. **状态污染**：prompt 内容混入共享状态，难以区分"编排数据"与"agent 记忆"；
4. **无会话记忆**：两次调用之间模型上下文断裂，只能靠人工拼接产物，
   无法支撑 agent 内部多轮工具调用（ReAct）的连续性。

## 2. 方案：持久 Worker 子 agent

```
                         ┌──────────────────────────────────────────┐
                         │              父图（编排层）               │
                         │  supervisor（决策+派发任务）              │
                         │  共享工作台：notes / draft / final_report │
                         └───────┬──────────────────────┬───────────┘
                                 │ 唤醒（并行）          │ 唤醒（串行）
                    ┌────────────▼─────────┐  ┌─────────▼────────────┐
                    │ Worker A 子图        │  │ Worker B 子图        │
                    │ · 自己的 messages 通道│  │ · 自己的 messages 通道│
                    │ · 自己的 checkpointer │  │ · 自己的 checkpointer │
                    │ · 线程 :agent_a      │  │ · 线程 :agent_b      │
                    │ · 工具: search_docs  │  │ · 工具: search_docs  │
                    │        fetch_wiki    │  │        summarize_notes│
                    │ · 技能包A（编译期注入）│  │ · 技能包B（编译期注入）│
                    └──────────────────────┘  └──────────────────────┘
```

### 2.1 编译期注入一次（tools / skills / system prompt）

```python
# workers.py：子 agent = 带自身消息历史的 ReAct 子图
worker_a = build_worker(worker_a_llm, system_a, [search_docs, fetch_wiki])
worker_b = build_worker(worker_b_llm, system_b, [search_docs, summarize_notes])
```

`build_worker()` 把 system prompt（角色 + 技能包 + 工具说明）与工具定义
**固定进子图结构**：`call_model`（带工具绑定）→ `call_tools`（ToolNode 语义）→
条件边决定继续循环还是结束。从此这些内容只存在于子图内部，父图状态中
永远不出现，运行时也从不重复组装。

### 2.2 运行期只唤醒（同一线程续跑）

父图节点只是"唤醒器"（wrapper），用子 agent 专属线程唤醒持久 worker：

```python
def _worker_config(parent_config, worker_key):
    parent_tid = parent_config["configurable"]["thread_id"]
    return {"configurable": {"thread_id": f"{parent_tid}:{worker_key}"}}  # 线程隔离

# 首次唤醒：注入 system prompt（仅此一次）
worker.invoke({"messages": [SystemMessage(system_a), HumanMessage(task)]}, wc)
# 再次唤醒：只追加新任务消息，子图自动从自己的检查点恢复完整历史
worker.invoke({"messages": [HumanMessage(新任务)]}, wc)
```

- **并行步骤**：路由返回 `["agent_a", "agent_b"]`，两个 wrapper 在同一
  super-step 并发唤醒各自 worker（线程 `:agent_a` 与 `:agent_b` 互不干扰）。
- **串行步骤**：路由只返回 `"agent_b"` / `"agent_a"`，被唤醒的 worker
  **带着自己之前的完整会话**接棒（B 记得自己步骤0 的调研对话；
  A 记得自己步骤0 的调研对话），同时从父图共享工作台读取对方产物。

### 2.3 三层状态各司其职

| 层次 | 载体 | 生命周期 | 内容 |
|---|---|---|---|
| **Worker 会话** | 子图 `messages` 通道 + 子图 checkpointer（线程隔离） | 贯穿整个任务 | 每个子 agent 的对话历史、工具调用轨迹 |
| **共享工作台** | 父图状态（`notes_a/draft/...`，reducer 累积） | 贯穿整个任务 | 子 agent 交付物，串行接棒时读取 |
| **编排轨迹** | 父图状态（`decision/step_done`）+ 父图 checkpointer | 贯穿整个任务 | supervisor 决策与进度 |

子 agent 的"独立状态"由前两层共同构成：**对话记忆在 worker 自己的
线程里，协作产物在共享工作台上**——既保持独立性，又支持串行接力。

## 3. 关于 token 的诚实说明（生产级真相）

必须区分两件事：

### 3.1 设计层（v2 已解决）
- system prompt / 工具 schema / 技能文档**只在编译期组装一次**，不再被
  反复拷贝进状态、不再由每次调用重新拼接 —— v1 的浪费根源消除。

### 3.2 协议层（无法消除，只能优化）
LLM API 本身是无状态的：**每次请求都必须携带完整对话历史**（含 system
前缀）。这不是框架问题，任何方案都绕不开。生产级的优化手段：

1. **Prompt Caching（首选）**：Anthropic / OpenAI / DeepSeek 等均支持
   对请求前缀自动缓存。system prompt + 工具定义构成稳定的长前缀，
   命中缓存后按"缓存读取价"计费（远低于全价），长 prompt 的成本问题
   基本被消除。这也是"tools 很多也不怕"的底气。
2. **历史裁剪 / 总结**：会话过长时用 `trim_messages` 截断、或定期把
   旧消息总结成摘要消息（LangGraph 官方 cookbook 有现成模式），
   控制请求体增长。
3. **长期记忆分层**：跨会话的关键结论存入 `BaseStore`（长期记忆），
   每次唤醒只注入相关片段，而不是全部历史（LangGraph 1.x 的 Store 机制）。

**结论**：v2 消除了"设计层浪费"（重复组装），协议层的成本用
prompt caching + 裁剪/总结 控制 —— 这才是可落地的生产形态。

## 4. v1 vs v2 对比

| 维度 | v1：无状态节点（supervisor_flow/） | v2：持久 Worker（本目录） |
|---|---|---|
| agent 形态 | 图节点函数，调用即焚 | 独立编译的 ReAct 子图 |
| 会话记忆 | 无，靠状态拼产物 | 子图 messages 通道 + 独立线程检查点 |
| tools / skills | 每次调用从状态现拼 | 编译期注入一次 |
| 内部多轮工具调用 | 不支持 | 支持（ReAct 循环） |
| 线程隔离 | 无 | `{tid}:agent_a` / `{tid}:agent_b` |
| 状态层次 | 单一共享状态 | worker 会话 / 共享工作台 / 编排轨迹 |
| token 成本 | 每步重注入完整 prompt | 固定前缀 + 历史增长（可缓存/裁剪） |
| 生产可用性 | 演示 | 接近生产（替换 Sqlite/Postgres saver 即可） |

## 5. 运行

```bash
cd persistent_agents
pip install -r requirements.txt

python -m flow.main            # mock 模式（无需 API Key）
python -m flow.main --real     # 真实 LLM（需 OPENAI_API_KEY）
```

### 观察点（mock 模式输出）

```
[Agent A] 唤醒（第 1 次：并行调研）              ← 两个 worker 并行唤醒
[Agent B] 唤醒（第 1 次：并行调研）
  [Agent A·技术调研员 会话] 模型上下文 2 条（system 固定 1 条 + 历史 1 条）
  [Agent B·文档撰写员 会话] 模型上下文 2 条（system 固定 1 条 + 历史 1 条）
[Agent B] 唤醒（第 2 次：撰写草稿接棒）          ← B 被再次唤醒
  [Agent B·文档撰写员 会话] 模型上下文 6 条（system 固定 1 条 + 历史 5 条）
                                                  ↑ 历史 1→5：B 带着步骤0 的完整会话接棒！
[Agent A] 唤醒（第 2 次：润色接棒）              ← A 同样记得自己的调研对话
  [Agent A·技术调研员 会话] 模型上下文 6 条（system 固定 1 条 + 历史 5 条）
```

三行关键证据：
1. **system 始终固定 1 条** → 技能/工具未重复注入；
2. **历史 1 → 5** → 同一 worker 的会话跨步骤持续（独立状态）；
3. **线程命名空间不同** → 两个 worker 记忆互不串扰。

## 6. 生产化清单

- 把子图/父图的 `MemorySaver` 换成 `SqliteSaver` / `PostgresSaver`，
  线程 id 即持久化键，进程重启后仍可续跑。
- supervisor 决策接 LLM 结构化输出（代码已内置 `SupervisorDecision`），
  并保留 `remaining_steps` 护栏 + 最大迭代熔断。
- 工具数量大时：子图编译期注入全部工具，LLM 请求侧靠 prompt caching；
  或用 `tool_node` + 动态工具路由（按技能包分组）。
- 长会话：在 worker 子图内加 `trim_messages` / 摘要节点。
