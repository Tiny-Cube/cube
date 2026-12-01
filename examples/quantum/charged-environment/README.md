# Na⁺ 环境中的苯二聚体

在同一坐标系冻结两个苯环。A 和 B 的环心分别为 (0,0,0) 与 (1.20,0.45,3.60) Å，Na 位于 (0.75,−0.35,−4.00) Å。各环均为中性闭壳层。示例分别对两组前线轨道做联合对称正交化，输出 2×2 耦合块和两个奇异值。详细推导、实算结果、文献和完整代码见[中文 PDF 教程](../../../docs/tutorials/benzene-na-transfer-zh.pdf)。

## 单独运行

在本目录中运行。可在任意具有 NumPy、SciPy、PySCF 的 Python 环境启动独立脚本，本例实测 Python 3.13、PySCF 2.15.0、NumPy 2.5.4、SciPy 1.18.1。

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "pyscf==2.15.0" "numpy==2.5.4" "scipy==1.18.1"
.venv/bin/python charged_dipro.py A.xyz B.xyz > my-vacuum.json
.venv/bin/python charged_dipro.py A.xyz B.xyz --charges Na.pc > my-sodium.json
.venv/bin/python charged_dipro.py A.xyz B.xyz --charges Na.pc --qm-na > my-explicit.json
```

`--charges` 可接受一行或多行外部点电荷（Å、e），所有位点都用同一坐标系。显式离子对照 `--qm-na` 仅适用于一行 +1e 的 Na 位点，此时只有 A、B 的片段参考轨道继续使用点电荷。复合体采用 A+B+Na、总电荷 +1，直接计算 94 个电子，投影时在 Na 原子轨道的行补零。记录的 2×2 耦合描述两环的片段子空间。在此几何和基组下，苯环 π* 子空间对复合体最低四个空轨道的平均覆盖为 1.0%。这四个轨道在 Na 上的 Löwdin 权重依次为 98.6%、97.2%、97.3%、96.1%，因此研究向离子转移电子时需要纳入离子轨道。

## 读取结果

| 输出字段 | 含义 |
|---|---|
| `hole` / `electron` | 苯的两条最高占据轨道（单体 #20,21）或两条最低空轨道（#22,23） |
| `J_meV` / `singular_values_meV` | 带符号的正交化环间耦合及两个基内旋转不变的奇异值，单位 meV |
| `effective_H_ev` / `overlap` | 四维正交化 Hamiltonian（eV）及正交化前的片段轨道重叠矩阵 |
| `mean_site_B_minus_A_eV` | 在电子轨道能量轴上，B 与 A 的平均对角块能量之差（eV） |
| `frontier_window_fraction` | 环上四维子空间在复合体前沿四个同占据类别的 MO 上的平均投影权重 |
| `complex_frontier_Na_weights` | 显式 Na 时上述四个 MO 各自的 Löwdin Na 原子轨道权重 |
| `Na_lowdin_charge_e` | 显式 Na 中由总占据密度得出的 Löwdin 原子净电荷（e），依赖基组和布居划分 |

`vacuum.json`、`sodium.json`、`explicit.json` 是三个模型的实算输出。`validation.json` 记录了独立检查点路径的最大耦合差、AO 算符残差和点电荷下的片段子空间保真度。脚本默认两个前线轨道，非简并的其他分子可以自行选择 `--width 1`。MD 快照有能级交叉时，应按片段轨道成分与跨帧重叠核对所选子空间。

## Wren 两阶段计算

在 Wren 仓库根目录按教程第 5 页或[工作流说明](../../../docs/pyscf-transfer-workflow.md)运行。配套 `transfer.toml` 的路径相对原示例目录解析。独立脚本和 Wren 都基于 PySCF，数值对照比较耦合奇异值，以排除简并轨道旋转对单个矩阵元的影响。

把一个额外电子实际加入这个体系后的局域态能量、自旋密度和环到 Na 的耦合见[95 电子捕获算例](capture/README.md)。
