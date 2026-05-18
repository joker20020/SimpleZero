# SimpleZero AlphaZero 架构文档

## 1. 目标与范围

SimpleZero 的第一阶段目标是在五子棋中复现 AlphaZero 风格的自博弈训练、蒙特卡洛树搜索和神经网络策略价值学习。架构需要同时满足三个方向：

- 面向五子棋可快速落地：规则清晰、训练闭环完整、便于验证。
- 面向多游戏可扩展：后续可以接入井字棋、黑白棋、围棋、象棋类变体或自定义棋盘游戏。
- 面向训练可观察：训练过程、模型表现、搜索行为、对局质量和异常样本都能被可视化和调试。

本架构以 Python 训练后端、可插拔 Game API、PyTorch 模型、Web 可视化控制台为推荐实现方向。

## 2. 总体架构

```mermaid
flowchart LR
    UI["可视化控制台"] --> API["训练与推理 API"]
    API --> Orchestrator["训练编排器"]
    Orchestrator --> SelfPlay["自博弈 Worker"]
    Orchestrator --> Trainer["模型训练 Worker"]
    Orchestrator --> Evaluator["评估 Worker"]
    SelfPlay --> MCTS["MCTS 搜索"]
    Evaluator --> MCTS
    MCTS --> Game["Game 插件接口"]
    MCTS --> Model["策略价值网络"]
    Trainer --> Replay["样本池"]
    SelfPlay --> Replay
    Evaluator --> Arena["模型竞技场"]
    Trainer --> Checkpoints["模型版本库"]
    Model --> Checkpoints
    Orchestrator --> Metrics["指标与事件日志"]
    UI --> Metrics
    UI --> Checkpoints
    UI --> Replay
```

系统按职责拆分为六层：

- 游戏规则层：定义状态、合法动作、胜负判断、对称增强和编码方式。
- 搜索决策层：实现 MCTS、PUCT、Dirichlet 噪声、温度采样和根节点分析。
- 模型层：实现策略价值网络、模型导出、版本加载和推理批处理。
- 训练层：实现自博弈、经验回放、监督目标生成、优化、评估和晋级。
- 存储层：保存对局、样本、模型、指标、配置和实验元数据。
- 可视化层：提供训练看板、棋局回放、搜索树分析、模型对比和调试工具。

## 3. 推荐目录结构

```text
simplezero/
  games/
    base.py
    gomoku/
      game.py
      encoder.py
      renderer.py
  mcts/
    node.py
    search.py
    batching.py
  models/
    base.py
    residual_policy_value.py
    registry.py
  training/
    self_play.py
    replay_buffer.py
    trainer.py
    evaluator.py
    orchestrator.py
  storage/
    checkpoints.py
    games.py
    metrics.py
    experiment.py
  api/
    server.py
    schemas.py
  ui/
    app/
  configs/
    gomoku.yaml
  tests/
```

顶层原则是“游戏独立、算法复用”。新增游戏时应优先只新增 `games/<game_name>/` 和配置文件，不修改 MCTS、训练器或 UI 主流程。

## 4. 核心抽象

### 4.1 Game 接口

所有游戏通过统一接口接入训练系统。

```python
class Game:
    name: str
    board_shape: tuple[int, ...]
    action_size: int

    def initial_state(self) -> State: ...
    def current_player(self, state: State) -> int: ...
    def legal_actions(self, state: State) -> list[int]: ...
    def next_state(self, state: State, action: int) -> State: ...
    def is_terminal(self, state: State) -> bool: ...
    def outcome(self, state: State) -> float: ...
    def encode(self, state: State) -> Tensor: ...
    def action_to_coord(self, action: int) -> tuple[int, int]: ...
    def coord_to_action(self, coord: tuple[int, int]) -> int: ...
    def symmetries(self, encoded_state: Tensor, policy: Tensor) -> list[tuple[Tensor, Tensor]]: ...
```

约定：

- `outcome` 从当前玩家视角返回，胜为 `1`，负为 `-1`，平为 `0`。
- `policy` 始终是长度为 `action_size` 的向量，非法动作在搜索和训练目标中置零。
- `encode` 不暴露具体棋类细节给模型层，只返回模型需要的张量。

### 4.2 五子棋实现

五子棋插件建议支持以下配置：

```yaml
game:
  name: gomoku
  board_size: 15
  win_length: 5
  allow_overline: true
  opening_rule: none
```

状态编码建议：

- 当前玩家棋子平面。
- 对手棋子平面。
- 最近一步位置平面。
- 当前玩家标识平面，可选。
- 禁手或特殊规则平面，可选。

动作空间为 `board_size * board_size`。如果后续支持落子之外的动作，例如认输、交换、跳过，应通过游戏配置扩展 `action_size` 和动作映射。

### 4.3 Model 接口

模型只依赖编码后的状态，不依赖具体游戏对象。

```python
class PolicyValueModel:
    def predict(self, batch_states: Tensor) -> tuple[Tensor, Tensor]: ...
    def save(self, path: str, metadata: dict) -> None: ...
    def load(self, path: str) -> None: ...
```

输出：

- `policy_logits`: shape 为 `[batch, action_size]`。
- `value`: shape 为 `[batch, 1]`，范围建议通过 `tanh` 限制在 `[-1, 1]`。

五子棋首版模型可采用轻量 ResNet：

- 输入卷积层。
- 6 到 12 个残差块。
- policy head 输出棋盘动作 logits。
- value head 输出局面价值。

为了便于扩展，模型注册表根据 `game.board_shape` 和 `game.action_size` 构建模型，而不是把五子棋尺寸写死。

## 5. AlphaZero 训练闭环

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant S as SelfPlay
    participant R as ReplayBuffer
    participant T as Trainer
    participant E as Evaluator
    participant C as Checkpoints

    O->>C: 加载当前最佳模型
    loop 每轮迭代
        O->>S: 分发模型版本和自博弈参数
        S->>R: 写入 state, pi, z 样本
        O->>T: 从样本池训练候选模型
        T->>C: 保存 candidate checkpoint
        O->>E: candidate vs best 对战评估
        E->>O: 返回胜率、置信区间、对局质量
        alt candidate 达到晋级阈值
            O->>C: 标记为 best
        else 未达标
            O->>C: 保留为历史候选
        end
    end
```

每一步自博弈产生训练样本 `(s, pi, z)`：

- `s`: 棋盘状态编码。
- `pi`: MCTS 根节点访问次数归一化后的策略目标。
- `z`: 最终胜负结果，按该状态行动方视角记录。

关键训练损失：

```text
loss = value_loss + policy_loss + c_l2 * l2_regularization
value_loss = mse(value_pred, z)
policy_loss = cross_entropy(pi, policy_logits)
```

训练数据增强通过 `Game.symmetries` 完成，五子棋可以使用旋转和镜像共 8 种对称变换。

## 6. MCTS 设计

MCTS 节点保存以下信息：

- `prior`: 神经网络给出的先验概率。
- `visit_count`: 访问次数。
- `value_sum`: 累积价值。
- `children`: action 到子节点的映射。
- `state_ref`: 可选，调试模式下保存状态引用。

选择公式使用 PUCT：

```text
score(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
```

建议特性：

- 根节点加入 Dirichlet 噪声提升探索。
- 支持推理批处理，多个自博弈 Worker 的叶子节点一起送入模型。
- 支持温度参数，开局采样、中后盘趋向贪心。
- 支持搜索调试快照，记录根节点 top actions、先验、访问次数、Q 值和最终选择。

调试快照建议结构：

```json
{
  "move_index": 42,
  "selected_action": 112,
  "root_value": 0.37,
  "actions": [
    {"action": 112, "prior": 0.18, "visits": 344, "q": 0.42},
    {"action": 111, "prior": 0.12, "visits": 218, "q": 0.39}
  ]
}
```

## 7. 存储与实验管理

推荐把训练产物拆分保存：

- `runs/<run_id>/config.yaml`: 实验配置快照。
- `runs/<run_id>/checkpoints/`: 模型权重与元数据。
- `runs/<run_id>/games/`: 自博弈棋谱，可使用 JSONL 或压缩二进制格式。
- `runs/<run_id>/samples/`: 训练样本分片。
- `runs/<run_id>/metrics/`: 标量指标、评估结果和系统指标。
- `runs/<run_id>/debug/`: 搜索树快照、异常对局、失败样本。

模型元数据建议包含：

```json
{
  "checkpoint_id": "ckpt_000120",
  "game": "gomoku",
  "board_size": 15,
  "iteration": 120,
  "training_steps": 48000,
  "elo": 1420,
  "created_at": "2026-05-18T00:00:00Z",
  "config_hash": "..."
}
```

## 8. 可视化与调试控制台

可视化控制台建议采用 Web UI，后端通过 REST 或 WebSocket 提供训练状态。第一版重点不是“花哨”，而是“信息密度高、状态清晰、调试顺手”。

### 8.1 总览页

展示：

- 当前 run、游戏、棋盘尺寸、训练轮次、最佳 checkpoint。
- 自博弈速度：games/hour、positions/sec。
- 训练速度：samples/sec、GPU 利用率、batch latency。
- 最新评估：candidate vs best 胜率、Elo 曲线、平均对局长度。
- 关键 loss：total、policy、value、regularization。

设计建议：

- 顶部固定实验选择器和运行状态。
- 主区域使用两列或三列指标面板。
- 曲线图使用清晰网格、可拖拽缩放、可切换平滑。
- 不用大面积装饰，优先保证训练时长时间盯屏也不疲劳。

### 8.2 棋局回放页

能力：

- 回放任意自博弈、评估局或人工对局。
- 显示每步落子、当前胜率估计、MCTS 访问分布。
- 支持跳到关键局面，例如价值突变、低置信选择、败着候选。
- 棋盘上用热力层叠加 policy prior、visit count 或 Q value。

五子棋棋盘视觉建议：

- 木纹或浅色棋盘背景可选，但默认使用干净的低饱和棋盘。
- 黑白棋子带轻微阴影，最后一步用细描边标记。
- 热力图透明叠加，避免遮挡棋子。
- 坐标轴可开关，便于调试动作映射。

### 8.3 搜索树分析页

展示单步 MCTS 的内部行为：

- 根节点 top actions 表格。
- `prior / visits / q / u / final_prob` 对比。
- 访问次数热力图。
- 搜索深度分布。
- 模型原始策略与 MCTS 修正后策略的 KL 差异。

这个页面用于定位两类问题：

- 模型先验明显错误，但 MCTS 能修正，说明训练数据或模型容量需要关注。
- MCTS 访问集中到坏点，说明价值评估、规则接口或终局回传可能有问题。

### 8.4 模型竞技场

支持：

- 任意两个 checkpoint 对战。
- 人类对战模型。
- MCTS 模型与纯策略模型对比。
- 固定开局批量评估。
- 查看胜率、执黑执白差异、平均步数和典型胜负模式。

## 9. API 设计

后端 API 建议保持简单稳定。

```text
GET  /api/runs
GET  /api/runs/{run_id}
GET  /api/runs/{run_id}/metrics
GET  /api/runs/{run_id}/checkpoints
GET  /api/games/{game_id}
GET  /api/games/{game_id}/moves/{move_index}/search
POST /api/arena/match
POST /api/inference/move
WS   /api/runs/{run_id}/events
```

事件流用于 UI 实时更新：

```json
{
  "type": "training.metric",
  "run_id": "gomoku_15x15_resnet",
  "step": 48200,
  "payload": {
    "loss_total": 2.13,
    "loss_policy": 1.72,
    "loss_value": 0.41
  }
}
```

## 10. 配置系统

所有实验通过配置驱动，避免把训练参数散落在代码里。

```yaml
run:
  name: gomoku_15x15_resnet
  seed: 20260518

game:
  type: gomoku
  board_size: 15
  win_length: 5

model:
  type: residual_policy_value
  channels: 128
  residual_blocks: 8

mcts:
  simulations: 400
  c_puct: 1.5
  dirichlet_alpha: 0.3
  exploration_fraction: 0.25
  temperature_moves: 20

self_play:
  workers: 8
  games_per_iteration: 256
  max_moves: 225

training:
  batch_size: 512
  steps_per_iteration: 1000
  learning_rate: 0.001
  replay_window_size: 500000
  weight_decay: 0.0001

evaluation:
  games: 100
  promotion_win_rate: 0.55
```

## 11. 扩展新游戏的步骤

新增一个游戏时，应只需要完成：

1. 实现 `Game` 接口。
2. 提供状态编码和动作映射。
3. 提供合法动作和终局判断测试。
4. 实现对称增强，若游戏没有对称性则返回原样。
5. 添加配置文件。
6. 可选添加棋盘渲染器，用于 UI 回放和调试。

必须为每个游戏补充的测试：

- 初始局面合法动作数量正确。
- 每个合法动作都能产生有效下一状态。
- 胜负和平局判断正确。
- 当前玩家切换正确。
- 编码 shape 与模型输入一致。
- 动作坐标互相转换无损。
- 对称变换后策略向量仍然对应正确动作。

## 12. 训练质量与调试策略

建议持续监控以下信号：

- policy loss 是否稳定下降。
- value loss 是否长期高于合理范围。
- 平均对局长度是否异常短或异常长。
- MCTS 访问分布熵是否过早塌缩。
- 新模型对旧模型胜率是否长期停滞。
- 同一 checkpoint 执黑和执白胜率是否严重失衡。
- 非法动作概率是否经常偏高。

常见问题定位：

```text
模型一直不进步
  检查 z 是否按当前玩家视角保存
  检查 MCTS 回传 value 是否每层取反
  检查 policy target 是否屏蔽非法动作
  检查 replay buffer 是否被过旧样本淹没

训练 loss 正常但对弈很弱
  检查评估是否使用了足够 MCTS simulations
  检查温度是否在评估时关闭
  检查棋盘编码当前玩家和对手是否反了

搜索选择明显非法或坐标错位
  检查 action_to_coord / coord_to_action
  检查对称增强后的 policy 映射
  检查 UI 坐标和后端坐标是否同一原点
```

## 13. 开发里程碑

### Milestone 1: 可运行五子棋闭环

- 完成 `Game` 接口和五子棋规则。
- 完成 MCTS。
- 完成轻量策略价值网络。
- 能进行自博弈并生成样本。
- 能训练并保存 checkpoint。

### Milestone 2: 评估与晋级

- 完成 candidate vs best 评估。
- 完成模型版本管理。
- 完成基础指标记录。
- 完成固定随机种子和可复现实验配置。

### Milestone 3: 可视化控制台

- 完成训练总览页。
- 完成棋局回放页。
- 完成搜索热力图。
- 完成模型竞技场基础功能。

### Milestone 4: 多游戏扩展

- 接入第二个简单游戏，例如井字棋或 Connect Four。
- 验证训练主流程不依赖五子棋特殊逻辑。
- 抽象通用棋盘渲染和动作热力图。

## 14. 技术选型建议

推荐组合：

- 训练与算法：Python、PyTorch、NumPy。
- 配置：YAML + Pydantic 校验。
- 后端服务：FastAPI + WebSocket。
- 指标：TensorBoard 起步，后续可接 MLflow 或自建 JSONL 指标库。
- 前端：React + TypeScript + Vite。
- 图表：ECharts 或 Recharts。
- 棋盘渲染：Canvas 优先，SVG 适合小棋盘，复杂热力图建议 Canvas。
- 存储：本地文件起步，规模变大后将元数据迁移到 SQLite 或 DuckDB。

首版应优先保证算法链路和调试透明度。等训练稳定后，再引入分布式自博弈、远程 Worker、混合精度训练和更复杂的实验管理。

## 15. 关键设计原则

- 游戏规则只存在于 `games/`，训练器不判断具体棋类规则。
- MCTS 只通过 `Game` 和 `Model` 抽象工作。
- checkpoint 必须携带完整配置和游戏元数据。
- UI 的每个图表都应能追溯到原始 run、step、game 和 checkpoint。
- 调试数据默认可关闭，避免拖慢大规模训练。
- 先实现单机稳定闭环，再扩展并行和分布式。

