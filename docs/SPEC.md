# Piston Pump Rank 契约规范

## 1. 输入请求记录字段

每条柱塞泵与阀组适配候选记录包含以下核心字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `req_id` | `str` | 工况选型请求编号（同一请求下包含若干候选阀组） |
| `manifold_shard` | `str` | 液压阀块分片标识 |
| `pump_series` | `str` | 轴向柱塞泵型号系列 |
| `candidate_idx` | `int` | 候选阀组序号 |
| `timestamp_ms` | `int` | 采样或选型请求时间戳（毫秒） |
| `displacement_cc` | `float` | 公称排量（cc/rev，需为正有限数） |
| `pressure_bar` | `float` | 工况工作压力（bar，需为非负有限数） |
| `flow_lpm` | `float` | 适配需求流量（L/min，需为正有限数） |
| `swash_deg` | `float` | 斜盘控制倾角（deg） |
| `suction_bar` | `float` | 泵吸油口压力（bar，用于空化风险检测） |
| `viscosity_cst` | `float` | 液压油运动黏度（cSt，需为正有限数） |
| `relevance_label` | `float` | 候选阀组适配标注权重（用于排序交叉熵目标分布） |
| `port_compatible` | `bool` | 油口通径与安装面是否兼容（`false` 时强制零贡献屏蔽） |
| `is_padding` | `bool` | 是否为微批补齐填充槽位（`true` 时全链路零贡献） |
| `sample_weight` | `float` | 样本权重（默认为 `1.0`） |

## 2. 时间窗与异常隔离规则

- 有效时间窗定义为 `[window_start_ms - late_grace_ms, window_end_ms]`。
- `timestamp_ms > window_end_ms` 判定为未来时间穿越并拒绝接入；`timestamp_ms < window_start_ms - late_grace_ms` 判定为超期迟到样本并拒绝。
- 非有限值（`NaN`/`Inf`）、负向传感哨兵（如 `-999.0`）或物理非法值会被记录至隔离计数并在后续归一化与梯度计算中置零。

## 3. 空化门控与提交仲裁

- 当某分片中有效样本吸油压力低于 `cavitation_bar_floor` 的比例超过 `cavitation_quarantine_ratio` 时，该分片被整体隔离，不参与梯度更新。
- 对压力超过 `long_tail_pressure_bar` 的高工况正常长尾分片，采用平滑降权因子保留其梯度信号，不予误杀。
- 写入 `pump_ckpt_wal` 前必须满足 `proposal.policy_version == current.policy_version`、`proposal.base_revision == current.revision` 且 `batch_id` 未在冻结表内。
- 幂等键为**规范请求摘要** `request_digest`（由 `batch_id`、时间窗、钉版策略坐标与规范排序后的全字段条目流计算，不含切批参数）：同一 `batch_id` 重传相同请求时返回 `IDEMPOTENT_REPLAY` 与首笔入账回执，不重复入账；同一 `batch_id` 携带不同请求时拒绝为 `REJECTED_IDEMPOTENCY_CONFLICT`（HTTP 409）。冻结检查优先于幂等重放，回滚冻结的批次重传一律拒绝。
- 策略回滚会将所有 `new_revision > target_revision` 的批次及显式撤回批次登记为冻结；其中曾产生隔离或降权告警的批次会追加 `ALARM_WITHDRAWN` 审计事件并计入回执 `withdrawn_alarm_batches`，告警随之撤回。

## 4. HTTP API 路由契约

- `GET /healthz`：健康检查与当前激活版本信息。
- `GET /routes`：列出服务暴露的所有路由。
- `GET /api/v1/pump/state`：查询当前策略版本、修订号、权重向量、检查点数量与冻结批次列表。
- `POST /api/v1/pump/batches`：提交工况适配排序微批，执行全链路处理、校验与 WAL 事务提交；响应携带 `request_digest` 供重传对账。
- `POST /api/v1/pump/policies/rollback`：回滚至指定 `target_revision` 并冻结滞留或被撤回的批次 ID；响应包含 `withdrawn_alarm_batches`（告警被撤回的批次）。
- `GET /api/v1/pump/audit`：获取提交账本、冻结记录、分片隔离摘要与策略修订历史。
