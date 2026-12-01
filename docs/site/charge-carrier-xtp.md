# 载流子输运与 VOTCA-XTP 对照

Cube 的材料输运入口是 `$charge-carrier`，也可独立运行 `$kmc`。本页比较一个固定 MD 快照中，局域电子或空穴在零电场下作独立、非相干跳跃的模型。两种程序只有在位点、周期镜像、电子态、能量零点、环境和数值参数匹配时，才适合逐边比较。XTP 核对版本为 `92d06d7a`。[XTP 输运理论](https://www.votca.org/xtp/transport_theory.html) · [XTP 速率实现](https://github.com/votca/votca/blob/92d06d7a8691b3528bfaa5368346287ad37c6ae4/xtp/src/libxtp/rate_engine.cc)

| 环节 | 两者共同的理论 | Cube 当前计算的具体范围 |
|---|---|---|
| 位点与邻居 | 用局域电子态及其相邻位点建立周期有向图 | Cube 从 HDF5 取坐标、分子 ID 和整数镜像。共轭原子的距离控制耦合邻居，完整分子的距离可单独控制 MM 环境。同一分子对的不同镜像是不同通道。 |
| 位点能 | 同一载流子在两个位点上的形成能之差驱动跳跃 | `four-point-adiabatic` 取各自优化几何的带电与中性总能量差。`dos` 读取逐帧位点表，空穴用 $+{\rm IE}$，电子用 $-{\rm EA}$。`uniform` 是显式指定的等能模型。垂直充电能和绝热充电能可给出不同无序，应记录来源。 |
| DIPRO 与 POD2 | DIPRO 投影收敛的二聚体算符。POD2 在完整 AB 的原始 AO 基上按片段分别求解广义本征方程 | Cube 用 PySCF / GPU4PySCF 产生电子结构，支持从检查点重算投影。每个片段各选一条实轨道时，可用下文的二态正交化公式。XTP 的 ipodcoupling 向速率网络写入选定的 HOMO–HOMO 或 LUMO–LUMO 元素。Cube 在近简并时可保留耦合矩阵，仅当汇总得到标量时才向材料 KMC 提供该通道。 |
| 环境 | 永久多极矩和诱导偶极可分别贡献静电和诱导能 | Cube 的位点 DOS 可用分子三态、GDMA 至四极、有限镜像壳和 Thole 极化。四点 QM/MM 可用冻结点电荷和 TPR 的 LJ；POD2 可用带冻结点电荷的 AB 检查点。XTP 另有周期 Ewald 背景和可极化嵌入。比较时须统一环境响应与边界。 |
| 跃迁、扩散和迁移率 | 在相同参数下用经典非绝热 Marcus 速率、连续时间跳跃及未折回位移。周期单载流子可另求解主方程修正场作参照 | Cube 的方向速率模型报告零场漂移对外场的导数，扩散由零场轨迹单独估计。XTP 的有限场漂移、飞行时间及多载流子排斥对应不同的观测协议。 |

在 Cube 原有的 `input` 中，单体和二聚体使用 `qc-engine = gpu-pyscf`。网络读取这些任务写出的耦合、位点和重组能结果，两套速率可以共用同一次量化。逐项比较电子结构时，应固定核坐标、片段原子与 AO 顺序、荷电与自旋、泛函、轨道及辅助基组、积分网格、收敛阈值和嵌入电荷。即使速率程序完全一致，这些输入的变化也会传递到最终迁移率。[XTP 的 POD2 入网实现](https://github.com/votca/votca/blob/92d06d7a8691b3528bfaa5368346287ad37c6ae4/xtp/src/libxtp/jobcalculators/ipodcoupling.cc#L610-L626)

环境模型的公式和适用范围可参阅 [XTP 周期静电](https://www.votca.org/xtp/ewald_embedding.html)、[XTP 极化](https://www.votca.org/xtp/polarizable_environment.html)和 [Cube 位点 DOS](site-energy-dos.md)。

## 从耦合和位点能到速率

两个片段轨道的重叠为 $s$，在 AB 的同一算符下有 $h_{ij},e_i,e_j$。在二态子空间对重叠矩阵作对称正交化，得到

$$
J_{ij}=\frac{h_{ij}-(e_i+e_j)s/2}{1-s^2}.
$$

Cube 的跳跃率取 $|J|^2$。材料组网读取 `VH_meV`、`VL_meV` 后除以 1000 转为 eV。DIPRO 的片段轨道来自 A、B 的单体计算；POD2 的片段轨道由 AB 算符的对角块给出。同一几何使用两种片段定义时，耦合大小可以不同。[DIPRO](https://doi.org/10.1039/C002337J) · [POD2](https://doi.org/10.1021/acs.jctc.0c00887)

定义 Cube 的 $\Delta G_{ij}=G_j-G_i$。XTP 的 `getdE12` 取 $U_{ij}=G_i-G_j$。在同一方向、同一 $\lambda$、零场时有

$$
 k_{ij}=\frac{2\pi}{\hbar}\frac{|J|^2}{\sqrt{4\pi\lambda k_BT}}
 \exp\left[-\frac{(\lambda+\Delta G_{ij})^2}{4\lambda k_BT}\right],
 \qquad (\lambda+\Delta G_{ij})^2=(U_{ij}-\lambda)^2 .
$$

例如本仓库 `runs/e006_9-32_0_transport/data/site-energies.csv` 的第 2000 帧，电子位点 1 和 15 分别为 −3.754020 和 −3.528476 eV。1→15 上坡 0.225544 eV。在 300 K、同一对称 $\lambda$ 下，正反速率比约为 $1.63\times10^{-4}$。这个比值只需位点能差；求两条绝对速率还需要该对的耦合与重组能。[XTP 转移理论式 8.5](https://www.votca.org/xtp/transfer_theory.html)

## 同一份四点结果生成两种速率

用 $R_0,R_q$ 表示中性和带电态的优化几何。单体的两种弛豫代价为

$$
 \lambda_i^0=E_{0,i}(R_{q,i})-E_{0,i}(R_{0,i}),\qquad
 \lambda_i^q=E_{q,i}(R_{0,i})-E_{q,i}(R_{q,i}).
$$

对 $i^qj^0\longrightarrow i^0j^q$，把终态放在跳跃前的几何上，再减去终态的最低能量。XTP 手册式 9.12 的两个方向分别是 $\lambda_{ij}=\lambda_i^0+\lambda_j^q$ 和 $\lambda_{ji}=\lambda_j^0+\lambda_i^q$。这里按物理能量组合定义输入，不能按其他软件的字段名称猜测四点能量对应关系。[XTP 四点法](https://www.votca.org/xtp/transport_theory.html#reorganization-energies) · [XTP 分子对方向](https://github.com/votca/votca/blob/92d06d7a8691b3528bfaa5368346287ad37c6ae4/xtp/include/votca/xtp/qmpair.h)

默认 `pair-reorganization-model = four-point-directional`。同一对分子共用 $|J|$，正向用 $\lambda_{ij}$ 和 $G_j-G_i$，反向用 $\lambda_{ji}$ 和 $G_i-G_j$。两个速率直接进入 CPU 或 GPU KMC。内重组能来自四点结果，冻结 MM 模型的外球松弛取零。任一方向的重组能低于 XTP 的有效下限时，组网报告错误并指出分子对。

`*_rates.json` 和 `*.kmc` 保存抽样用的有向边。有逐位点四点分量时，`*_xtp_rates.csv` 另列起终点、镜像、两套驱动力符号、方向重组能、XTP 速率和抽样速率。旧归档保留逐位点四点分量时可以重建方向速率。手工指定每条边时，`reorganization_ev.electron` 可写为 `{"forward": 0.25, "reverse": 0.35}`，`forward` 对应记录的 source→target 和 image。

复算以前的对称模型可显式选 `four-point-mean`，两向共用算术平均。选 `four-point-equivalent` 还要求两方向在相对容差 $10^{-4}$、绝对容差 $10^{-6}$ eV 内一致。历史网络仅有标量重组能时，省略模型字段会沿用该标量，两向均可计算。

## 可重算的非等价二聚体

设单体 A 的 $(\lambda^0,\lambda^q)=(0.08,0.22)$ eV，B 为 $(0.13,0.17)$ eV。取 $J=0.010$ eV，$G_B-G_A=0.050$ eV、300 K 和零外球项。下表的 XTP 一列来自编译上游 C++ `Rate_Engine::Rate` 后的运行值，Cube 公共控制入口对同一组四点数据进行了回归比对。

| 方向 | 内重组能（eV） | 上游 XTP（s⁻¹） | Cube 实际 KMC（s⁻¹） |
|---|---:|---:|---:|
| A→B | 0.25 | 1.03052501524 × 10¹¹ | 1.03052501524 × 10¹¹ |
| B→A | 0.35 | 2.35491668743 × 10¹¹ | 2.35491668743 × 10¹¹ |

参考驱动为 `tests/reference/xtp_carrier_rates.cc`，在已安装相应 VOTCA 开发库、Eigen 与 HDF5 的系统中，用 C++17 链接 `votca_xtp` 和 `votca_tools` 运行。Cube 侧可在仓库根目录运行下面的测试。它经过控制解析、四点组网、双向速率、镜像反转及 KMC 输出。该对照从已知量化参数开始，跨软件的 SCF、环境和 100 分子材料迁移率仍需在相同物理输入下分别验证。

```bash
uv run --no-sync python -m unittest discover -s tests -p test_charge_transport.py -v
```

## 从速率到材料迁移率

用 $Q$ 表示由两向速率构成的连续时间生成矩阵。轨迹按 $\pi Q=0$、$\sum_i\pi_i=1$ 的稳态概率选择初态，等待时间为 $-\ln u/\sum_j k_{ij}$。跨盒位移为 $\mathbf d_{ij}=\mathbf r_j-\mathbf r_i+\mathbf mH$。中心化位移协方差的长时斜率给出 $2D$。两向重组能不等时，速率比可能偏离位点能给出的玻尔兹曼因子，甚至在周期回路上产生零场漂移。

方向模型的迁移率取稳态漂移在零场处的导数。设 $z=-1$ 为电子、$z=+1$ 为空穴，场强用 V/m，位移用 m，能量用 eV。保持 $J$ 和 $\lambda$ 固定，在每条边上取

$$
\Delta G_{ij}(\mathbf F)=G_j-G_i-z\mathbf F\cdot\mathbf d_{ij},\qquad
\mu_{\alpha\beta}=10^4 z\left.\frac{\partial v_\alpha}{\partial F_\beta}\right|_{\mathbf F=0}
\quad[\mathrm{cm^2/(V\,s)}].
$$

Cube 对有限周期网络的主方程解析求导。记 $\mathbf b_i=\sum_j k_{ij}\mathbf d_{ij}$，$\mathbf v=\pi\mathbf b$。解 $Q\chi=\mathbf v-\mathbf b$；把 $\pi Q=0$ 对场求导，得到
$\partial_F\mathbf v=\sum_{ij}\pi_i(\partial_F k_{ij})(\mathbf d_{ij}+\chi_j-\chi_i)$。这一项同时包含跃迁速率和稳态占据随场的变化。结果写在 `carriers.<通道>.mobility.tensor_cm2_Vs`，对应的零场漂移为 `zero_field_drift_m_s`。单独的轨迹估计给出扩散和抽样误差。周期回路位移全部闭合时，长时扩散和迁移率均为零。

显式对称模型可由平衡扩散得到 Einstein 迁移率。在两向相同的周期链上，方向模型的漂移导数也恢复这一结果。[XTP 体相输运](https://www.votca.org/xtp/transport_theory.html#bulk-transport-in-a-periodic-box) · [Cube GPU KMC](gpu-kmc.md)

有限输运场的场功、割线和微分迁移率，以及电解质进入通道后的充电响应，见[外场与电解质](field-and-electrolyte.md)。
