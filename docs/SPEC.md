# 系统契约与接口规范 (`SPEC.md`)

## 1. 数据输入契约

每条真空结晶罐糖膏采样记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `pan_id` | `str` | 结晶罐编号（如 `PAN-A1`） |
| `lot_id` | `str` | 煮糖批号（如 `LOT-2026-01`） |
| `sample_ts_ms` | `int` | 采样毫秒时间戳 |
| `brix_raw` | `float` | 实测折光锤度（°Bx） |
| `temp_c` | `float` | 糖膏温度（°C） |
| `supersaturation` | `float` | 过饱和度比值 |
| `crystal_pct` | `float` | 晶粒含量百分比 |
| `vacuum_kpa` | `float` | 罐内真空度（kPa） |
| `seeding_target` | `float` | 起晶控制目标响应 |
| `pan_weight` | `float` | 样本置信权重（>0） |
| `is_pad` | `bool` | 微批尾部补齐标记 |

## 2. 状态与版本契约

- 规则版本记录（`RuleProfile`）：包含 `rule_version`、`revision`、`reference_temp_c`、`brix_temp_coeff`、`ridge_lambda`、`base_lr`、`max_grad_norm`、`falsegrain_z_limit`。
- 提交批次必须携带 `batch_id`、`rule_version`、`expected_revision` 与 `idempotency_key`。
- 发生规则回滚或迟到结晶罐撤回时：
  - 对应 `rule_version` 之后的新版本提交记录及检查点标记为 `frozen`；
  - 被撤回的 `pan_id` 写入撤回账本并从后续活跃分片合并中剥离；
  - 对受影响批次重建安全检查点并记录对账差异。

## 3. CLI 子命令规范

- `python3 -m massecuite_grad.cli demo`：运行多罐微批起晶对齐流程并输出 JSON 摘要（含批间最大偏差、有效/隔离罐数、版本修订号、对账编号）。
- `python3 -m massecuite_grad.cli bench --items 1500 --batch-size 50`：运行可配置规模的线性吞吐、P95 延迟与 `tracemalloc` 峰值内存探测。
- `python3 -m massecuite_grad.cli fault-replay`（别名 `fuzz`）：执行乱序、变切批、补齐槽位、大基线偏移、失效传感器与迟到撤回故障回放校验。
- `python3 -m massecuite_grad.cli shard-replay --items 1200 --batch-size 56 --shard-count 6`：执行分片收集会话对拍回放（分片重试去重、乱序续报、尾批补位、超窗拒收、回滚作废、起晶指导门控、与整罐直报权重一致性及耗时/峰值内存预算）。
- `python3 -m massecuite_grad.cli serve --host 0.0.0.0 --port 8000`：启动标准库 HTTP API 服务。

## 3.1 分片收集会话契约

- `open_session(batch_id, shard_keys|shard_count, window_*, batch_size, seeding_threshold, bounds, idempotency_key)`：绑定当前激活规则版本与计划分片键集合；`bounds` 申报单片缺片对投种统计量的最大扰动（槽位数、单槽权重上限、目标值域）。
- `offer_shard(batch_id, shard_key, records)`：同一分片键同摘要重试返回 `duplicate` 且不改变收集集；同键异摘要抛 `ShardConflictError`；计划外分片键抛 `UnknownShardError`；超窗读数在入口拒收并计数。
- `guidance(batch_id, threshold=None)`：返回 `send_early`（缺片不能改变投种判断或已收齐）或 `wait_complete`（缺片可能翻转判断），附精确有理数区间 `[interval_low, interval_high]`；不产生任何账本写入。
- `finalize(batch_id)`：缺片时抛 `ShardSessionIncompleteError`；收齐后一次性落账，权重与整罐直报一致；重复落账由账本幂等键去重。
- 规程回滚（或版本失配）后，未落账会话立即作废：`offer_shard`/`finalize` 抛 `ShardSessionVoidedError`。

## 4. HTTP API 规范

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 存活与 SQLite WAL 状态检查 |
| `GET /routes` | 已注册 HTTP 路由清单 |
| `GET /api/v1/pan/state` | 当前激活规则版本、修订号、起晶控制权重及冻结状态 |
| `POST /api/v1/pan/batches` | 提交多罐微批记录，返回归约权重、分片合并摘要与审计编号 |
| `POST /api/v1/pan/policies/rollback` | 回滚至目标规则版本（可附带迟到罐撤回列表），冻结陈旧批次并返回恢复权重 |
| `GET /api/v1/pan/audit` | 返回近期归约前后对账记录与撤回隔离明细 |
| 其他路径 | 返回 `404 Not Found` |
