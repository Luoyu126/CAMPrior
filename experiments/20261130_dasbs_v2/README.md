# 路线 2 重启：DASBS（用能量定义终点的离散薛定谔桥）+ 缓冲区、热启动、稳定化

方案 `docs/20261130/plan_route2_v2.md`（用户 11-30 确认按推荐执行），进度 `docs/20261130/status_route2_v2.md`。
新选项见 `cam/solvers/dasbs.py` 文件头（`--dasbs_buffer/--dasbs_refresh`、`--dasbs_tau_steps/--dasbs_stage_epochs`、
`--dasbs_lr_low`、`--dasbs_cap`、`--dasbs_pretrain`），测试 `cam/tests/test_dasbs_solver.py`。

- `launch_small.sh` / `evaluate_small.sh`（R0）：2B 的小图设置（`experiments/20261125_dasbs_crossgraph`，第 1 轮修复：EMA 0.999、sb 阶段 300 + 150、72 epoch），
  新选项放在 `EXTRA`；精确评测对每张图枚举全部状态，与精确薛定谔桥比总变差（评测带 cap 的 run 要 `EVAL_EXTRA=--dasbs_cap`）。
  ```bash
  X="--dasbs_buffer 32 --dasbs_refresh 0.3 --dasbs_cap"
  EMA=0.999 TAG=bufcap SB_STAGE=300,150 EPOCHS=72 EXTRA="$X" bash experiments/20261130_dasbs_v2/launch_small.sh sb 0
  EMA=0.999 TAG=bufcap EXTRA="$X" bash experiments/20261130_dasbs_v2/launch_small.sh ml 0
  ```
- `pretrain.sh <gpu> <sb|ml>`：RB-small 上控制器的热启动预训练（KaMIS 多解上的 bridge matching），每种参考过程一个。
