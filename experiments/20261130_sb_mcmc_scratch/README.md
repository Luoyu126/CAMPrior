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
- 评测：训练结束后自动在验证锚点（第 64–499 张）上评后验 50 / 10 / 5 步（`eval_run.sh`，只在最后一个 epoch 的检查点存在时才评），不评 renoise（用户 11-30）。
- 参照：1C 的"KaMIS 多解 + 薛定谔桥 ω = 0.35，从零 400 epoch"在后验采样器下：锚点 50 步 19.628 / 19.608、10 步 19.548 / 19.555、5 步 19.420 / 19.443
  （种子 0 / 1；它的 best.pt 按 renoise 验证选），
  `runs/experiments/20261125_sbdifusco_rbsmall/20261125_sbdifusco_rbsmall_sb_w0.35_soft_s[01]`。

```bash
bash experiments/20261130_sb_mcmc_scratch/launch.sh 0 mcmc_r6_T0.25_M128 0.35 none 0
bash experiments/20261130_sb_mcmc_scratch/launch.sh 1 mcmc_r6_T0.5_M128 0.35 none 0
# eval_run.sh <gpu> <run name> 0.35 <training pid>
```

## 三组对比（用户 11-30）

三组都从零训练 400 epoch、单卡、同样的超参数；验证（选 best.pt）与评测都用 D3PM 后验采样器。**结果报告在测试集上**（用户 11-30：1000 张测试图，
best.pt 仍按验证集选；`test_eval.sh` 在验证锚点评测之后接着评测试集后验 50 / 10 / 5 步，不评 renoise）。

| 组 | 终点 | 配对 | run |
|---|---|---|---|
| 1 | 单个 KaMIS 标签（`data/rb_small_sb/single_kamis_loaderorder.pt`，数据集自带标签） | 无：普通监督学习（ω = 0，原版余弦加噪） | `single_kamis_w0_s0`（GPU 2） |
| 2 | KaMIS 多解 + 局部扰动，∝ exp(\|s\|/0.25)，半径 6 | 闭式薛定谔桥，ω = 0.35：每次抽完噪声起点，按 Sinkhorn 配对选终点 | `mcmc_r6_T0.25_M128_w0.35_s0`（GPU 0） |
| 3 | 同上，T = 0.5 | 同上 | `mcmc_r6_T0.5_M128_w0.35_s0`（GPU 1） |

```bash
bash experiments/20261130_sb_mcmc_scratch/launch.sh 2 single_kamis 0 none 0
```

## 测试集结果（12-01，RB-small 测试集 1000 图，D3PM 后验采样，20 条链取最好，种子 0，不 renoise）

| 组 | 50 步 | 10 步 | 5 步 |
|---|---|---|---|
| 1：单 KaMIS 标签 SL | 19.502 | 19.415 | 19.222 |
| 2：MCMC 扰动 T = 0.25 + 闭式 SB（ω = 0.35） | 19.535 | 19.431 | 19.306 |
| 3：MCMC 扰动 T = 0.5 + 闭式 SB（ω = 0.35） | 19.409 | 19.321 | 19.182 |

逐图配对差（相对第 1 组，自助法 95% 区间）：
- 第 2 组：50 步 +0.033 [−0.003, +0.068]；10 步 +0.016 [−0.020, +0.052]；5 步 +0.084 [+0.046, +0.122]
- 第 3 组：50 步 −0.093 [−0.129, −0.057]；10 步 −0.094 [−0.132, −0.058]；5 步 −0.040 [−0.080, +0.001]

单种子；与路线 1' 的结论一致（T = 0.25 中性、少步数有增益；T = 0.5 有害）。
