# Prism Paper Trading 使用指南

## 快速开始

```bash
# 1. 初始化（一次性，会清空之前的状态）
.venv/bin/python prism_paper.py start --capital 10000 --reset

# 2. 在 tmux 里启动 loop（后台持续运行）
tmux new -s prism
.venv/bin/python prism_paper.py loop
# Ctrl+B D 分离会话

# 后续重连
tmux attach -t prism

# 3. 随时查看状态（在任意终端）
.venv/bin/python prism_paper.py status
.venv/bin/python prism_paper.py status --full   # 含全部交易历史

# 4. 看实时日志
tail -f paper.log
```

## 工作原理

- 每 4 小时整点（UTC 00:00, 04:00, 08:00, 12:00, 16:00, 20:00）+ 30 秒触发一次 tick
- tick 时拉最新 4h K 线，跳过最后一根（可能未收盘），按策略规则判断
- 持仓时：更新 trailing stop，触发则平仓
- 空仓时：检查 Donchian breakout + EMA200 过滤，符合则模拟开仓
- 状态写入 `paper_state.json`，日志写入 `paper.log`

## 策略参数（v1.1 最佳）

| 参数 | 值 |
|------|---|
| 周期 | 4h |
| Donchian | 40 |
| ATR trailing | 3× ATR(14) |
| 趋势过滤 | EMA200 |
| 方向 | both（多空双向） |
| 单笔风险 | 0.5% |
| 手续费 | taker 0.04% + slip 0.02% |

## 异常恢复

- 如果 Mac 重启 / tmux 进程死掉 → 重新启动 loop（状态自动恢复）：
  ```bash
  tmux new -s prism
  .venv/bin/python prism_paper.py loop
  ```
- 如果某次 tick 网络异常 → loop 内部已捕获，等 60 秒重试
- 状态会被 `last_processed_ts` 记录，重启后**不会重复处理同一根 K**

## 退出 / 重置

```bash
# 优雅退出 loop（保留状态）
# 在 loop 终端按 Ctrl+C

# 彻底重置（删除状态文件）
.venv/bin/python prism_paper.py reset
```

## 预期验证目标

- **30-60 天内至少 3-6 笔交易**（基于 365d 回测 35 笔的频率）
- **PF > 1.2**（回测 PF 1.43，实盘允许些许下降）
- **最大回撤 < 5%**（回测 -1.52%，给保守 buffer）
- **月度盈亏平均为正**（回测 12 月中 6 正 6 负但期望正）

如果 60 天后这些指标都满足，可以考虑 $500-1000 实盘验证。否则继续优化或回到策略阶段。
