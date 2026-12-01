# 外加电场、电解质离子与体积电容

源漏方向的输运场 $\mathbf F$ 决定载流子沿哪一方向漂移。通道相对参比电极的电位 $U$ 决定通道充了多少电。模拟 OECT 时，应分别记录这两个量，同时记录温度、离子种类和浓度、通道含水量及体积。

## 1. 源漏场怎样进入 KMC

设电子的电荷为 $-e$、空穴为 $+e$，用 $z=-1,+1$ 区分。每个快照先给出同一参考下的位点自由能 $G_i$（eV）、电子耦合 $J_{ij}$ 和正反向四点重组能。晶胞矢量是矩阵 $H$ 的行。一次真实跳跃可能越过周期边界，由边的整数镜像 $\mathbf m$ 决定实际位移。电场以 V/m 输入，以下位移要用 m：

$$
\mathbf d_{ij}=\mathbf r_j-\mathbf r_i+\mathbf mH,\qquad
\Delta G_{ij}(\mathbf F)=G_j-G_i-z\,\mathbf F\cdot\mathbf d_{ij}.
$$

$\mathbf F\cdot\mathbf d$ 的数值单位为 V，对单电荷就是 eV 中的做功。反向位移和驱动力换号，$\lambda_{ji}$ 从反方向的四点能量取得。设温度为 $T$，Cube 将修正后的驱动力直接代入每个方向的 Marcus 速率：

$$
 k_{ij}=\frac{2\pi |J_{ij}|^2}{\hbar\sqrt{4\pi\lambda_{ij}k_BT}}
 \exp\!\left[-\frac{(\lambda_{ij}+\Delta G_{ij})^2}{4\lambda_{ij}k_BT}\right].
$$

这一处理假设给定场强下的几何、$J$、$\lambda$ 和环境极化可沿用输入参数。如果量化模型已经包含同一个外加势降，要在定义 $G_i$ 时扣除已计入的一次场功。强场明显改变分子态或形貌时，要在对应条件下重新参数化。[Marcus 原始论文](https://doi.org/10.1063/1.1742723) · [VOTCA XTP 输运理论](https://www.votca.org/xtp/transport_theory.html)

在同一场下求解稳态概率 $\pi Q=0$ 后，$\mathbf v=\sum_{ij}\pi_i k_{ij}\mathbf d_{ij}$，单位为 m/s。输出有三个不同读数：

| 结果字段（每个载流子的 mobility 对象） | 物理量 |
|---|---|
| `drift_m_s`、`zero_field_drift_m_s` | 工作场和零场的粒子漂移矢量，保留方向。电子通常逆电场漂移。 |
| `longitudinal_secant_cm2_Vs` | 非零场下，$10^4 z[\mathbf v(\mathbf F)-\mathbf v(0)]\cdot\hat{\mathbf F}/|\mathbf F|$。回答“加这个场后，沿场方向平均增加了多少漂移”。 |
| `tensor_cm2_Vs` | 工作点的微分张量 $10^4 z\,\partial v_\alpha/\partial F_\beta$。回答“再改变一点场，漂移会改变多少”。 |

$10^4$ 把 m² 换成 cm²。独立的方向重组能可能在零场产生残余环流；应同时检查零场漂移及逐边速率。平衡、满足详细平衡的零场网络可以用 Einstein 关系 $\mu=eD/(k_BT)$ 验算。有限场下扩散取中心化均方位移，直接从稳态漂移求响应。当前模型每条轨迹只有一个载流子。

从项目根目录运行以下已附算例：

```bash
uv run --extra transport cube examples/electrochemistry/field.input
```

例子是周期为 10 Å 的合成链，300 K 下沿 $+x$ 加 $10^7$ V/m，一跳对应 0.010 eV 场功的绝对值。电子漂移为 −23.833 m/s，空穴为 +65.203 m/s。电子的纵向割线迁移率为 0.023833，微分迁移率为 0.023998 cm²/(V·s)。配置在 `$kmc` 中使用 `electric-field-v-m = 10000000,0,0`，省略时三分量均为零。逐边数据在 `electron_rates.json`，汇总在 `result.json`。对真实各向异性材料，可对三个晶轴及正负场分别计算，并比较场强减半后的弱场斜率。

## 2. 离子进入后怎样求迁移率

1. 在给定盐活度、温度、含水量和电位下，取得平衡的含离子形貌。对代表性帧保留溶剂、离子、反离子及周期盒，记录体积和电势参考。带净电荷的周期盒还需说明中和和长程静电边界，所有态和帧使用一致的电势零点。
2. 指定哪些分子或片段承载电子。慢离子作冻结环境时，以含离子的同一快照计算位点能、耦合及重组能。可把离子放入受参数支持的显式 QM/MM 环境，或导入外部计算的含离子参数。离子引起的位点势移、极化和结构无序可以同时影响跳跃；对已经嵌入的贡献避免二次叠加。固定点电荷本身没有可占据的轨道。如果 Na 等离子可能捕获电子，要为该氧化还原态验证自由能、耦合和重组能，再把它加入电子网络。[XTP 位点能与环境极化](https://www.votca.org/xtp/transport_theory.html)
3. 用 `$kmc input = network.json` 输入只含电子输运位点的图。网络的 `sites` 填离子构型下的 $G_i$，`pairs` 填同一构型的 $J_{ij}$、两向重组能及周期镜像。每个条件分别计算，再按其采样权重统计漂移及误差。慢离子下可以先算冻结快照，再做系综统计。离子在一次载流子传输期间已显著运动时，需要时间相关网络或耦合电子–离子动力学；高掺杂下还需考虑占据排斥和载流子相互作用。这些效应超出当前独立单载流子 KMC。
4. 固定离子构型的电子填充可用 `$dos mode = gdma-thole`、`input = geometry.h5`、`site-energies = sites.csv`、`molecules = 1,2` 指定承载电子的分子。CSV 使用 `frame,time_ps,mol,EA_site_eV`。所选帧和每个活性位点必须完整；归一化体积取整帧盒体积。此导入路径允许使用外部混合体系位点能。自动 GDMA 路径目前使用同一套中性/正/负分子态参考，混合材料需要与物种匹配的参数。

## 3. 两种体积电容各需要哪些数据

**固定离子的电子填充电容。** 一个分子提供一个独立电子添加态 $\epsilon_i=-\mathrm{EA}_i$。能量用 eV，$V_s$ 为快照 $s$ 的盒体积（cm³）。令 $f_{si}=[1+\exp((\epsilon_{si}-E_F)/k_BT)]^{-1}$，电子密度与填充电容的正值为

$$
 n(E_F)=\left\langle V_s^{-1}\sum_i f_{si}\right\rangle_s,\qquad
 C^*_{\mathrm{fill}}(E_F)=\frac{e}{k_BT_{\rm[eV]}}
 \left\langle V_s^{-1}\sum_i f_{si}(1-f_{si})\right\rangle_s .
$$

这里每移动 1 V，对应费米能绝对变化 1 eV。Cube 对离散能级直接计算热导数；体积 DOS 曲线的高斯展宽只用于展示。比较实验栅压要另确定 $E_F(U)$ 及其导数。沿周期盒的均匀输运场没有单值周期标量势，因此不能给每个折回盒子的位点加上 $-z\mathbf F\cdot\mathbf r_i$，再把所得 DOS 当作栅压下的平衡电容。[Friedlein、McLeod 与 Rivnay，式 (5)](https://doi.org/10.1016/j.orgel.2018.09.010)

**离子可重新平衡时的通道微分电容。** 在每个通道相对同一参比电极的电位 $U$、同一温度和电解质化学势下独立平衡，测量或模拟带符号的平均通道充电量 $\langle Q_{\rm ch}\rangle$。例如积分扣除了漏电和背景的电子充电电流得到通道电荷。采用固定、明确的参考体积：

$$
 C^*_{\rm ch}(U)=\frac{1}{V_{\rm ref}}\frac{d\langle Q_{\rm ch}\rangle}{dU}.
$$

必须说明通道电子电荷、栅极电荷和电压极性约定。若记录的是外加栅压，得到的就是相对于该栅压的器件响应，转换到通道电位需要电压分配。电子电荷和补偿离子电荷的绝对值相加会重复计数；电中性的整盒净电荷也不能代表电极输送的电荷。指定干膜体积还是某一平衡溶胀体积，供所有电位统一归一化。不同盐浓度、温度、明显的迟滞分支应分别拟合。电双层与电子化学势可以共同决定充电曲线。[Tybrandt 等的两相模型](https://doi.org/10.1126/sciadv.aao3659)

```ini
$dos
do = 1
mode = electrochemical-capacitance
input = charging.csv
reference-volume-angstrom3 = 10000
output = results/charging
$end
```

`charging.csv` 的两列为 `potential_V,channel_charge_e`，第二列以基本电荷为单位，电子过量时为负值。同一电位多行视作等权样本；程序先求均值，再对**相邻的不同电位**求差分，输出区间边界、均值、样本数和带符号的 F/cm³。只有一个电位时无法求斜率。平衡数据及其统计独立性、观测体积和电位参考由数据提供者确定。

```bash
uv run --extra dos cube examples/electrochemistry/charging.input
```

示例中通道电荷由 −2 到 −1 个基本电荷，电位由 −0.2 升到 −0.1 V，参考体积 10000 Å³，故 $C^*=160.218$ F/cm³；最后一个区间得到 80.109 F/cm³。CSV 和 PNG 均在算例的 `results/charging/` 下。这是验证单位与斜率的合成数据。真实材料须提供各电位平衡后的充电数据。

**实现位置。** `src/cube/transport/network.py` 计算场功及速率，`response.py` 在给定场求稳态响应。`src/cube/dos/filling.py` 实现电子填充，`electrochemical.py` 对平衡充电量求导。`tests/test_bias_and_ions.py` 检查场反向、两种载流子、电容符号与单位及电子位点选择。
