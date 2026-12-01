# Charge-carrier：控制文件到静态 KMC

本分支已接入主模块内部选择、参数网络导入、量化结果组网、Marcus 速率、独立单载流子 KMC、扩散／迁移率张量与收敛诊断。当前协议是**静态快照、零电场、经典非绝热 Marcus、独立单载流子**；轨迹支持 CPU 和 GPU，方向模型从同一静态网络计算零场弱场响应。

## 主模块

```text
$charge-carrier
do = 1
get_dimers_monomers = 1
one-mol = 1
two-mol = 1
reorganization-energy = 1
kmc = 1
$end
```

字段决定本主流程调用哪些子模块；1 请求，0 跳过，省略保留旧自动调度。相应模块仍需自己的设置段。关闭前处理后，下游必须有明确的已有输入；配置缺失在科学计算前报错。子模块自身 `do=1` 是独立请求，因此主模块的 `one-mol=0` 不会取消独立单体请求。子模块明确 do=0 而主流程显式请求 1 时报告冲突。根 input 的子模块 do 被注释，便于直接用主段控制流程；独立执行时再启用相应 do。

主模块只请求参数准备、没有 KMC 任务时，仍报告 prepared / kmc_not_requested，退出码 2。只有 KMC 与指定统计诊断完成才报告载流子 completed；欠采样报告 partial。不会把量化准备成功当成迁移率完成。

## 不运行量化的完整示例

```bash
uv sync --locked --extra transport
uv run --extra transport cube examples/charge-carrier/input --plan
uv run --extra transport cube examples/charge-carrier/input
uv run --extra transport cube examples/charge-carrier/input --resume
```

该例将四个前处理开关置 0、kmc 置 1，读取合成一维周期链。空穴／电子各 512 条轨迹，和解析 D=k a² 对照。参数没有材料测量含义。需要完整 MD/量化链时使用 workflow 和对应 GPU 量化 extra。

`$kmc` 可在三个主模块全关时通过自身 `do=1` 独立运行，沿用同一实现。

## KMC 设置

```text
$kmc
# do = 1
input = charge-network.json
output = results/charge-carrier
backend = python
carriers = hole,electron
temperature = 300
duration = 1e-9
trajectories = 128
samples = 51
seed = 42
max-events = 1000000
fit-start = 0.5
relative-tolerance = 0.25
trace-trajectories = 3
exact-max-sites = 512
$end
```

温度 K，时间 s；每条轨迹相同物理时长。samples 至少 5，fit-start 在 0 与 0.9 之间；小于四条轨迹可以产生轨迹，但不提供可靠统计区间，报告 partial。每条轨迹达到 max-events 而时间未到时记录截断，不把余下位移固定填满来伪造完成。relative-tolerance 是统计区间范数与时间窗变化的诊断目标，不能代替时间、轨迹数、尺寸和形貌收敛研究。

input 与 manifest/couplings/reorganization 两种来源互斥。材料 KMC 的 backend 支持 python 和 gpu；四语言通用 KMC1 核心仍可独立使用。

## 参数网络格式

见 [完整合成网络](../examples/charge-carrier/chain.json)。`schema=cube-charge-network-1`：

- `lattice_angstrom`：3×3，行向量为 a、b、c，有限右手非退化晶胞。
- sites：唯一 id、材料坐标中的 position_angstrom、各载流子的 free_energy_ev。
- pairs：唯一 id、source/target、三个整数 image、各载流子的 coupling_ev 与 reorganization_ev。

每个 pair 是一个无向周期通道，程序生成正反两条边；不要重复提供反向 pair。允许同一对位点不同镜像与自镜像。位移 `r_j-r_i+image@cell` 以 m 累积。缺失耦合不是 0；非连通正速率网络需先显式选择连通组分，避免未定义初态组分权重。当前不自动删除位点或补耦合。

位点能是该载流子形成的自由能**模型**，不是自动读取的 HOMO/LUMO 能。显式 uniform 必须在网络中写零值，或在量化组网中指定 uniform，不能依赖隐含填零。成对重组能可写为 `{"forward":0.25,"reverse":0.35}`（eV），分别对应本记录的 source→target 和反向。标量输入表示两向共用。参见 [VOTCA 的输运理论](https://www.votca.org/xtp/transport_theory.html) 与本仓库 [符号契约](research/transport-theory.md)。

## 本次／已有量化结果到网络

完整链默认使用本次提取 manifest、two-mol 的 transfer_integrals.csv 和 reorganization-energy 的完整四点 JSON。跳过这些前处理时可显式指定：

```text
$kmc
manifest = mol/frame2000/manifest.json
couplings = mol/frame2000/qc/two-mol/transfer_integrals.csv
reorganization = reorganization-index.json
site-energy-model = four-point-adiabatic
pair-reorganization-model = four-point-directional
output = results/charge-carrier
$end
```

reorganization-index.json 内容为 `{"1":"path/1/reorganization.json","2":"path/2/reorganization.json"}`，其中路径相对该索引文件。couplings 使用 cube 输出列 dimer、mol_i、mol_j、VH_meV、VL_meV；dimer 与镜像必须逐项对应 manifest。所有所需通道／位点参数必须完整。

重组能模块还会在每帧的重组能输出根目录生成 `hole.csv` 和 `electron.csv`（只生成
`carriers` 请求的通道）。例如默认位置为 `mol/frame2000/reorganization/hole.csv`，
每个分子一行，`mol` 对应 manifest 的分子 ID；直接输入 XYZ 时使用文件名标识。
自定义 `output` 时表格放在该目录，多帧则分别放在其中的 `frameNNNN` 目录。

```csv
mol,E0_R0,Eq_R0,Eq_Rq,E0_Rq,charged_relaxation,neutral_relaxation,total
```

四点能量 `E0_R0`、`Eq_R0`、`Eq_Rq`、`E0_Rq` 单位为 **Hartree**；
`charged_relaxation`、`neutral_relaxation`、`total` 单位为 **eV**。
其中 `charged_relaxation = (Eq_R0 - Eq_Rq) × Hartree转eV系数`，
`neutral_relaxation = (E0_Rq - E0_R0) × Hartree转eV系数`，`total` 为两项之和，即重组能。
CSV 表头保持上述格式，不插入单位行；`workflow.json` 的 `csv` 和 `csv_units` 同时记录路径及单位。
每完成一个分子更新汇总，`--resume` 复用结果时也会重建表格。表格仅包含本次选择中完成的分子；
运行失败或尚未完成时可能只有部分行，整体完成状态以 `workflow.json` 为准。
完整的四点 JSON、优化结构、日志和检查点继续保存在各分子子目录，供审计和 KMC 读取。

site-energy-model 可选 uniform、four-point-adiabatic 或 dos。four-point-adiabatic 使用 `Eq(Rq)-E0(R0)` 近似形成自由能。dos 按帧、时间与分子 ID 读取位点表，空穴取 IE，电子取 −EA。

从 i 到 j 的四点内重组能为 `neutral_relaxation_i + charged_relaxation_j`。默认 four-point-directional 分别将两个方向的重组能传入 Marcus 式，用于实际轨迹。显式 four-point-mean 可复算采用平均值的平衡 KMC。four-point-equivalent 额外要求两向在 rtol=1e-4、atol=1e-6 eV 内一致。来自四点的网络另写逐方向 `*_xtp_rates.csv`，包含 XTP 原始方向速率与实际抽样速率。冻结 MM 模型的外球松弛取零。[公式、符号与跨软件数值验证](site/charge-carrier-xtp.md)

新提取清单保存 transport_position_angstrom。旧单体已居中，不能用其 XYZ 均值重建材料位点；仅在原始 MD 的来源哈希一致时重读原坐标。为避免误用旧缓存，提取指纹版本更新为 3；可使用新输出目录重新提取，或跳过提取并指定已有清单及可核实 MD 来源。

多帧本次流程逐帧匹配量化结果，每帧独立 KMC，输出到 frameNNNN。不能把多个快照当作同一条动态轨迹拼接。外部单个耦合/重组索引配多帧不自动复用，须逐帧运行或由本次工作流提供逐帧结果。

## 输出和解释

result.json 保存输入／实现哈希、模型范围、轨迹事件数、正反速率诊断、周期输运秩、张量与收敛状态。另写：

- network.json：归档参数网络；`*_rates.json`：定向速率与 eV ΔG。
- `*.kmc`：SI 单位 KMC1 图，可供原四语言通用程序读取。
- `*_traces.json`：指定前几条轨迹，包含事件、位点、未折回位移及终止观测。
- `*_samples.npz`：等物理时间采样；截断后未知位置为 NaN，不用于迁移率拟合。
- `*_observations.csv`：均值和中心化协方差。

有限时间扩散由中心化位移协方差斜率的一半得到，轨迹间 jackknife 给出标准误。方向速率模型从网络稳态起步，迁移率取稳态漂移对外电场的零场导数，结果见 `carriers.<通道>.mobility.tensor_cm2_Vs`。该张量来自主方程，轨迹抽样误差属于扩散估计。对称平衡模型另有 Einstein 迁移率。

位点数在 exact-max-sites 以内时另输出渐近扩散参照。该上限不限制方向模型的弱场迁移率。周期回路平移秩为 0 时长时扩散和迁移率为零，短时拟合保存在 `estimate.finite_window_fit`。

`--resume` 校验输入和实现指纹以及所有输出文件哈希，复用相同的已结束 completed/partial 结果。它不延长已算轨迹、不恢复中断轨迹；改变 duration、轨迹数或实现后使用新输出目录。partial 表示需要检查或增加采样，退出码 2，不代表获得了收敛材料迁移率。
