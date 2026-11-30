# 从零训练：KaMIS 多解 + 局部扰动 + 能量加权的终点分布，闭式薛定谔桥（11-30）

用户 11-30 的要求：从头训练（不从已有检查点出发），终点为"KaMIS 多标签 + 局部扰动、按能量函数加权"的分布，用薛定谔桥连接均匀起点。
暂不做严格消融。

- 终点：`cam/scripts/sb/mcmc_labels.py` 生成的集合：从 KaMIS 多解出发的 Metropolis 链，只在离某个 KaMIS 解 Hamming 距离 ≤ 6 的独立集内游走，
  平稳分布 ∝ exp(|s| / T)，每图 128 个样本（统计见 `docs/20261128/status_route1prime.md` 11-28 02:35、02:56）：
  - T = 0.25：平均大小 19.94（KaMIS 20.16），次优 18%；
  - T = 0.5：平均大小 18.87，次优 68%。
  （T = 1 在路线 1' 的继续训练中明显有害，未跑。）
- 薛定谔桥：闭式 Sinkhorn 配对，ω = 0.35（路线 1' 表明 DSBM 收敛到同一个配对，没有额外收益）。势函数 `data/rb_small_sb/logg_mcmc_r6_T*_M128_w0.35.pt`。
- 训练：从零 400 epoch，单卡 batch 40，50 步余弦表，软标签，与路线 1 的 1C 相同（`launch.sh`，沿用阶段 E 的启动脚本）。
- **采样器：D3PM 后验**（用户 11-30 决定，薛定谔桥的严格采样，见 `docs/20261130/decision_sb_sampler.md`），包括每个 epoch 的验证（选 best.pt）。
  11-30 最初按 renoise 启动的两个 run 训练约 25 分钟后停掉重来，目录保留为 `*.renoise_aborted`。
- 评测：训练结束后自动在验证锚点（第 64–499 张）上评后验 50 / 10 / 5 步，另评 renoise 50 步只作对照（`eval_run.sh`，只在最后一个 epoch 的检查点存在时才评）。
- 参照：1C 的"KaMIS 多解 + 薛定谔桥 ω = 0.35，从零 400 epoch"在后验采样器下：锚点 50 步 19.628 / 19.608、10 步 19.548 / 19.555、5 步 19.420 / 19.443
  （种子 0 / 1；它的 best.pt 按 renoise 验证选），
  `runs/experiments/20261125_sbdifusco_rbsmall/20261125_sbdifusco_rbsmall_sb_w0.35_soft_s[01]`。

```bash
bash experiments/20261130_sb_mcmc_scratch/launch.sh 0 mcmc_r6_T0.25_M128 0.35 none 0
bash experiments/20261130_sb_mcmc_scratch/launch.sh 1 mcmc_r6_T0.5_M128 0.35 none 0
# eval_run.sh <gpu> <run name> 0.35 <training pid>
```
