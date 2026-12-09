> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Piston Pump Rank (`piston_pump_rank`)

液压轴向柱塞泵排量、压力与阀组工况适配排序微批分片聚合与梯度累积系统（纯 Python 3.11 标准库实现）。

## 核心能力

- **请求批接入与时间窗门控** (`hydraulic_req_in`)：接入柱塞泵排量、工作压力、流量、斜盘倾角与阀组接口兼容性请求，支持任意微批切分、尾包填充标记及时间窗防穿越拦截。
- **零贡献掩码与稳健标准化** (`flow_zero_mask`)：隔离非法读数与传感哨兵，对填充槽位与不兼容油口执行严格零贡献掩码，并基于锚点平移的两趟统计矩完成特征标准化与方差下界保护。
- **确定性二叉树分片归约** (`manifold_tree_red`)：按规范主键排序并构建平衡二叉树高精度累加归约，保证逐条、微批、整批、乱序及多阀块分片切分结果完全一致。
- **稳健排序梯度累积与调度** (`valve_rank_accum`)：基于峰值平移的对数概率归一化计算阀组选型排序梯度，配合微批未归一化累积、合并后单次归一化、L2 范数裁剪及版本化衰减调度。
- **空化风险门控与撤回拦截** (`cavitate_risk_gate`)：识别吸入压力低于空化门限的异常分片并执行隔离，同时对高压力长尾正常分片执行降权保留；拦截过期策略版本及已冻结迟到批次提交。
- **SQLite WAL 检查点账本** (`pump_ckpt_wal`)：持久化策略版本、模型权重、检查点快照、幂等提交摘要与乐观锁回滚冻结记录。
- **五态等价校验与线性基准** (`manifold_replay_bench`)：验证五种切分与重排形态下的数值一致性，并通过 `tracemalloc` 监控线性复杂度与内存峰值。

## 快速运行

```bash
# 运行端到端诊断演示
PYTHONPATH=src python3 -m piston_pump_rank.cli demo

# 运行 O(N) 线性吞吐与内存基准
PYTHONPATH=src python3 -m piston_pump_rank.cli bench --items 1500 --batch-size 50

# 运行故障回放与数值等价校验
PYTHONPATH=src python3 -m piston_pump_rank.cli fault-replay

# 启动 HTTP 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m piston_pump_rank.cli serve --host 0.0.0.0 --port 8000

# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 容器部署

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18413/healthz
```
