# 路线 2 重启进度（方案 `plan_route2_v2.md`）

上下文被压缩后先读本文件。

## 正在跑的任务

| 任务 | 进程 | 设备 | 预计结束（UTC） |
|---|---|---|---|
| R0 小图 DASBS（sb）+ 缓冲区 + cap（`20261130_dasbs_v2_small_sb_s0_bufcap`），训练后自动精确评测（`eval_small_sb.log`） | 3071040 | CPU 8 线程 | 训练约 01:20，评测约 02:30 |
| R0 小图 memoryless（ml）+ 缓冲区 + cap（`20261130_dasbs_v2_small_ml_s0_bufcap`），训练后自动精确评测 | 3071052 | CPU 8 线程 | 训练约 00:40，评测约 01:50 |
| RB-small 控制器预训练，sb 参考（α = 0.5）（`20261130_dasbs_v2_pretrain_sb_s0`） | 3078642 | GPU 3 | 100 epoch，待估 |
| RB-small 控制器预训练，ml 参考（α = 0）（`20261130_dasbs_v2_pretrain_ml_s0`） | 3078667 | GPU 4 | 同上 |

（另有路线 1 的三组从零训练实验在 GPU 0–2，22:46 / 22:58 启动，训练约 03:10–03:20 结束，之后评锚点和测试集，见 `experiments/20261130_sb_mcmc_scratch/README.md`。）

## 执行记录

- 11-30：用户确认方案，按推荐执行（缓冲区 + 热启动 + 稳定化先上；热启动用 KaMIS 多解做 bridge matching 预训练；离线探索第二步）。
- 实现（`cam/solvers/dasbs.py`，默认全部关闭，2B / 2C 可复现）：滚动缓冲区、分段温度、低温低学习率、平滑的控制器上限（cap）、热启动预训练；
  测试 `cam/tests/test_dasbs_solver.py` 12 项通过，其中热启动目标的条件期望在 memoryless 参考下与精确控制器一致（误差 < 1e-9）。
  - cap 的选择：截断目标会让不动点有偏（2C 小图精确计算已证实），所以改用重参数化 log Φ = c − softplus(c − u)，c = log(2/Γ(t, t+h))：
    精确值低于 c 时最优解不变；高于 c 时每步翻转概率本来就是 1；梯度不再被极大的目标无限拉大。
- R0 小图：沿用 2B 第 1 轮修复的设置（对照 2B：sb 总变差 0.175、ml 0.134），加缓冲区（每图 32 对，刷新概率 0.3）与 cap。
- RB-small 预训练：每种参考各一个，100 epoch，AdamW 常数学习率 1e-3、EMA 0.999、cap；第 0 个 epoch 后验证 17.4–17.7（近随机，正常）。
