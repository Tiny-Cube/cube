# 固态位点态密度（GDMA / Thole）

一个样本是一个 MD 帧中的一个中心分子。每种载流子、每个位点产生一个能量；3 帧、每帧 100 个分子对应 300 个 EA 和 300 个 IE。此分布反映指定形貌与电荷局域模型中的能量无序。晶体能带、轨道投影和振动谱另有单独定义。[Mondal 等，Fig. 4 与计算方法](https://doi.org/10.1063/5.0049513)

## 能量与符号

气相采用各电荷态参考几何上的单点总能量。令 $U_s$ 为中心分子处于态 $s$ 时与环境相关的能量，$\\Delta U_s=U_s-U_0$，每项分为永久静电和诱导两部分。Cube 采用正电离能和正电子亲和能的约定：

$$
IE_i=(E_+-E_0)_{\\rm gas}+\\Delta U_{+,i},\\qquad
EA_i=(E_0-E_-)_{\\rm gas}-\\Delta U_{-,i}.
$$

GDMA 从每态 FCHK 的 SCF 密度分配原子电荷、偶极和无迹四极矩。使用 SWITCH 4、最高秩 2；逐态检查未校正总电荷误差小于 $10^{-4}e$、还原的偶极误差至多 0.008 $e a_0$。失败时径向/角向网格依次由 80/590 提至 100/1202、140/2030。三态通过后，用键连原子的局部轴将张量转移到 MD 构型。原子各向同性极化率在同一态内同比缩放，拟合分子参考极化率张量行列式的立方根，保留拟合张量供检查。[Stone 的 GDMA 方法](https://doi.org/10.1021/ct050190%2B)

以内球中的原子为可极化位点，用指数 Thole 阻尼（$a=0.39$）修正点偶极间相互作用。求解 $A\\boldsymbol\\mu=\\mathbf F$ 后，诱导能为 $-\\tfrac12\\boldsymbol\\mu^T\\mathbf F$。外球提供永久多极矩。内、外球都按完整分子的质心到中心分子质心的距离选取，显式枚举满足半径的晶胞镜像。拟合采用同种、同原子顺序的分子，当前元素参数覆盖 H、C、N、O、S，且键连几何需能定义局部轴。收敛研究可改变半径和帧数，重新比较均值、宽度与谱边。[Thole 原文](https://doi.org/10.1016/0301-0104(81)85176-2)

## 从三态波函数开始

以下控制文件独立运行。给出已优化的中性单重态和两个离子双重态 FCHK，含极化率、偶极和 SCF 密度；MD 盒来自 Cube HDF5，单位 Å、ps。气相单点默认用 M06-2X/6-311+G(d,p)。GDMA 读取输入 FCHK 的密度，所以应记录生成它们的方法和基组。

```ini
$dos
do = 1
mode = gdma-thole
input = geometry.h5
frames = 0,1000,2000
neutral-fchk = neutral.fchk
cation-fchk = cation.fchk
anion-fchk = anion.fchk
cpu-cores = 8
gpu-count = 1
gdma-workers = 3
threads = 4
qc-engine = gpu-pyscf
inner-radius = 30
outer-radius = 50
output = dos-results
$end
```

```bash
uv sync --locked --extra dos --extra quantum-cuda13
uv run --no-sync cube input --plan
uv run --no-sync cube input
```

GDMA 是独立的本机可执行程序。可将它放入 PATH，也可用 `gdma-executable` 指定完整路径。纯 CPU 时安装 `--extra dos`，设置 `gpu-count = 0` 和 `qc-engine = pyscf`。CPU 极化使用稠密线性求解，内区有 $N$ 个原子时，矩阵为 $3N\\times 3N$；大内区需评估主机内存或单卡显存。

## 资源上限

| 字段 | 实际作用 |
|---|---|
| `cpu-cores` | 一次 DOS 作业及其子进程共享的逻辑 CPU 上限。Linux 在作业原有亲和性集合中选取，设置在隔离进程内生效。新模式默认使用可见 CPU 中至多 4 个。 |
| `threads` | 单个 SCF 的主机线程上限，受 cpu-cores 限制，GPU 模式也有 CPU 工作。 |
| `gdma-workers` | 从头计算时最多同时启动的 GDMA 进程数。每套参考有 3 个态，实际并发至多为三者中最小值：该设置、CPU 核数、态数。 |
| `gpu-count` | 新计算默认 1，归档出图为 0。在已分配的 CUDA_VISIBLE_DEVICES 中依次取卡。固态能量按 (帧, 分子) 划分，每个 worker 使用一张卡，最后按帧号与分子号汇总；单帧也可拆分。气相单个 SCF 使用一张卡。 |

例如调度器分配了设备 2、5，可在 `CUDA_VISIBLE_DEVICES=2,5` 的环境下设置 `gpu-count = 2`。这两个编号是示例，实际可见的设备数在运行时检查。既有单体、周期和紧束缚 DOS 路线可设置 CPU 上限和 0/1 张卡；相应数值或量化后端在该模式下须支持所选设备。

## 从已有 Rocky 环境能量出图

```ini
$dos
do = 1
mode = gdma-thole
input = sampling.h5
frames = 0,1000,2000
environment-data = .
inner-radius = 30
outer-radius = 50
cpu-cores = 2
gpu-count = 0
output = dos-checked
$end
```

目录包含 `neu.json`、`cat.json`、`ani.json`（state、charge、converged、energy_Eh）以及每个选定帧的 `env-frame<ID>-r30-50.csv`。CSV 需要 frame、time_ps、mol、cat/ani 的 static_eV 与 induction_eV、neutral/cat/ani 的 resid；准确列名可见生产 CSV 或 `dos/site_dos.py::site_rows`。HDF5 确定应有的分子、帧和时间。程序拒绝缺行、重复位点、非有限能量和超限的极化残差。相对路径按控制文件所在目录解析。结果完成后用 `--resume` 对照输入指纹和输出哈希复用。

| 文件 | 含义 |
|---|---|
| `site-energies.csv` | 每行一个 (frame, mol)，含 EA/IE 的环境静电、诱导修正及最终能量，单位 eV。 |
| `dos-bins.csv` | EA 和 IE 分开按 Freedman–Diaconis 规则分箱，每个通道的概率密度积分为 1，单位 eV⁻¹。 |
| `site-dos.png` | 位点直方图、同均值与总体标准差的高斯曲线及经验谱边。EA 取均值加两倍标准差，IE 取均值减两倍标准差。 |
| `result.json` | 帧数、样本数、气相基准、逐通道均值/总体标准差/谱边、资源与文件指纹。 |
| `gdma/`、`gas/`、`polarizability-fit.json`、`sites.npz` | 从头计算额外保留的积分网格、日志、SCF 记录与原子模型，可追查造成位点差异的输入。 |

源码位于 `src/cube/dos/`。从 `control.py` 到 `resources.py` 可追踪控制文件和资源隔离；`site_model.py` 调用 Cube SCF、GDMA 和极化率拟合；`thole.py` 建立局部轴、镜像球及各态多极矩；`site_worker.py` 分发位点，CPU 使用 `thole_cpu.py`，GPU 使用 `thole_gpu.py` 和 `embedding.cu`。`site_dos.py` 汇总全部位点并写图和结果表。

## 体积 DOS 与电子填充电容

从头计算或导入环境能量时，有晶胞的归档会自动产生电子体积 DOS 和填充电容。已有最终位点能时，以下控制文件可以直接重画曲线。改变温度时指定新的输出目录。旧版无晶胞的采样文件仅支持原有的概率谱。

```ini
$dos
do = 1
mode = gdma-thole
input = geometry.h5
site-energies = previous/site-energies.csv
frames = 0,1000,2000
temperature = 300
output = filling-300K
$end
```

温度单位为 K，默认 300，必须为有限正数。CSV 需要 `frame,time_ps,mol,EA_site_eV`，每个选中帧的每个分子各有一行，时间和分子编号与 HDF5 一致。每个分子提供一个首次电子加入位点。令 $E_i=-\mathrm{EA}_i$，第 $s$ 帧晶胞体积 $V_s$ 由 Å³ 转为 cm³，每个位点的权重为 $w_i=1/(N_{\rm frame} V_s)$。电子体积 DOS 用归一化高斯核展宽，标准差为 0.050 eV，曲线面积为单位体积位点数。

在给定费米能级，$f_i=[1+\exp((E_i-E_F)/k_BT)]^{-1}$。电子数密度为 $n=\sum_i w_i f_i$，填充电容为 $C^*_{\rm fill}=q\sum_i w_i f_i(1-f_i)/(k_BT)$，其中能量用 eV，$q$ 用 C。这一步直接对原始位点求和。与实测栅压电容比较还需描述离子补偿及电势分配。[Friedlein 等，公式（5）](https://doi.org/10.1016/j.orgel.2018.09.010)

`electron-filling.csv` 的四列依次为电子能量或费米能级 (eV)、体积 DOS (cm⁻³ eV⁻¹)、已占据电子数密度 (cm⁻³) 和填充电容 (F cm⁻³)。`electron-filling.png` 绘制 DOS 和电容两幅曲线，`result.json` 中的 `electron_filling` 记录温度、逐帧体积、位点密度、峰值及峰位。实现见 `src/cube/dos/filling.py`。
