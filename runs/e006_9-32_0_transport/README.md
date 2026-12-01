# e_006_ether_9-32_0 的电子迁移率和体积填充电容

取 GROMACS 的第 2000 帧（20 ns），盒内 100 个分子、8600 个原子，温度为 300 K。这里的电容是每个分子一个电子加成位点模型的电子填充贡献。迁移率是零场、单载流子、静态快照下的弱场漂移迁移率。两项计算共用同一帧的固态电子加成能。

## 从 MD 到 Cube 的输入

1. `extraction.input` 使用 GRO、TPR、XTC 和 `data/core.txt`。把轨迹文件放到 `md/` 后可执行 `cube extraction.input`。本例已经带有提取好的 `data/geometry.h5`。所选 core 最近原子距离小于 5 Å 的 413 对形成连通的 100 位点网络。分子对的 MM 环境按完整原子间 6 Å 阈值提取。
2. `data/site-energies.csv` 来自该体系已有的 Cube 三态电子结构、GDMA 多极矩和 Thole 极化结果。程序只读取第 2000 帧，按帧号、时间与分子号匹配 100 个 EA。已核对 DOS 使用的轨迹与本次归档在该帧的原子顺序、坐标、盒矢量和原子电荷一致。
3. `index_reorganization.py` 导入同一帧已有的 100 个电子四点法结果，核对 MD 输入摘要、逐分子几何、态收敛和冻结环境，再生成 `data/reorganization-index.json`。这组独立的重组能作业使用 5 Å 的冻结 MM 环境以及原力场 LJ，耦合使用 6 Å 冻结点电荷。这两个环境截断是本例的建模选择。单体输入原始结构取自同一帧，每个分子的四点法随后分别优化中性态和阴离子态。

## 输入与调用

安装 Cube 工作流及对应 CUDA 版本的 GPU4PySCF 后，进入本目录运行。若使用仓库环境，可将以下 `cube` 命令替换为 `uv run cube`。在 gpu-sui 上，GPU 计算由 Slurm 分配。调度脚本的 Python 解释器和环境路径在 `environment.sh`。

| 控制文件 | 调用 | 输出 |
|---|---|---|
| `filling.input` | `cube filling.input` | `results/filling/electron-filling.csv`、`electron-filling.png`、`result.json` |
| `pairs.input` | `cube pairs.input --resume` | `results/pairs/<dimer>/ab.chk`、`transfer.json`、汇总 `transfer_integrals.csv` |
| `kmc.input` | `cube kmc.input --resume` | `results/kmc/network.json`、`electron_rates.json`、MSD 统计、迁移率和收敛诊断 `result.json` |

若要单独检查单体，`cube one-mol.input` 在 1 号分子的冻结 MM 环境中运行中性单点，改为 `use-qmmm = false` 并更换输出目录即可计算真空参考。独立的 POD2 计算仅需要分子对检查点。

`input` 把以上三个模块放在一起。若已备齐 `data/reorganization-index.json`、相应重组能记录、归档和位点表，可在同一 8 卡分配中执行 `cube input --plan`、`cube input`。实际提交采用分阶段控制，以便上游量化尚在计算时先取得电容。各阶段的输出目录相同。复用不同控制文件前应检查工作流指纹，使用新的目录可保留之前的结果。

```bash
# 八卡作业申请 32 个 CPU 核、8 张 RTX 5090 和 256 GiB 主机内存。
# Cube 每卡处理独立 dimer，单个 SCF 使用 4 个 CPU 核作为主机线程。
sbatch filling.sbatch
pairs_job=$(sbatch --parsable pairs.sbatch)
# 上游四点法也已完整结束时
sbatch --dependency="afterok:${pairs_job}" kmc.sbatch
```

本次在 yy 的 `~/codex/e006-pod2-transport-iKoLvOSP` 提交。电容作业为 `13521`，POD2 八卡作业为 `13520`，后续迁移率作业为 `13522`。此次还给迁移率作业设置了对四组既有重组能作业的依赖，`index_reorganization.py` 会检查是否 100 项均已成功。电容复用位点能，仅需一个 CPU 核。KMC 在每个电子跃迁都有参数后使用一张 GPU 并行推进 4096 条各 10 ns 的轨迹。

## 计算模型与读数

对每个分子对，POD2 使用 B3LYP/6-31G(d,p) 的 AB 单个 QM/MM 检查点，在原始 AO 基组按片段分块解广义本征问题，再对两个片段的 LUMO 做二态 Löwdin 修正。单态通道写入 `VL_meV`。已用四对已有的 GPU4PySCF 检查点独立算过，绝对耦合见 [同一检查点的 POD2 和 DIPRO 对照](results/checkpoint-check/summary.json)。[VOTCA 实现](https://www.votca.org/xtp/transport_theory.html#pod2) · [Ghan 等，2020](https://doi.org/10.1021/acs.jctc.0c00887)

迁移率使用 $G_i=-\mathrm{EA}_i$，$\Delta G_{ij}=G_j-G_i$。本地算例控制文件使用 `four-point-directional`。从 i 跳到 j 取 i 的中性弛豫加 j 的带电弛豫，反向交换两分子的角色。两个速率直接用于轨迹。2026-12-01，yy 的待运行作业 13522 和报告作业 13524 已在原依赖链上接入方向速率版本，生产场为零。独立的 Slurm 验证 13545 在 RTX 5090 抽样 7290 次跃迁；模型对的两个方向得到 1.03052501524×10¹¹ 和 2.35491668743×10¹¹ s⁻¹，均与逐边参考值一致。例如 1→15 的 $\Delta G$ 为 +0.225544 eV，15→1 为 −0.225544 eV。全部 413 对的 $|\Delta G|$ 在 0.000329 至 0.680564 eV 之间。[逐对驱动力](results/electron-driving-energies.csv)

对电容，令 $f_i=[1+\exp((G_i-E_F)/k_BT)]^{-1}$。当能量和 $k_BT$ 均以 eV 表示时，$C_\mathrm{fill}=e\sum_i f_i(1-f_i)/(Vk_BT)$。本帧体积为 94,868.26 Å³，位点密度为 $1.05409\times 10^{21}$ cm⁻³。Cube 在 300 K 给出峰值 **406.42 F/cm³**，对应 $E_F=-3.68969$ eV。单帧结果独立于先前三帧平均值。[电容曲线](results/filling/electron-filling.png) · [原始 CSV](results/filling/electron-filling.csv)

运行 `python report.py` 可生成 [结果汇总](results/summary.json)。迁移率项在完整网络计算完成后才会出现数值。读取 `results/kmc/result.json` 的 `carriers.electron.mobility.tensor_cm2_Vs`，三维方向平均为张量迹除以三。零场漂移与该导数分别保存。轨迹的 jackknife 标准误和拟合窗口变化用于检验扩散估计。

也可以单独运行 `cube-transfer pod2.toml`，从已完成的 1–15 二聚体检查点重新计算 POD2。`a_atoms="1-86"` 与 `b_atoms="87-172"` 是该检查点的 QM 原子编号。MM 点电荷已包含在保存的电子算符中。该步骤只做分块对角化和投影。
