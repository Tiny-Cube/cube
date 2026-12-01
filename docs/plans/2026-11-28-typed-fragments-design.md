# 按分子类型提取单体、dimer 和 fragment

`$get_dimers_monomers_fragments` 将每个选中帧的完整单体、分子对、单片段和片段对写入 `wren-geometry/2` HDF5 归档。每个原子在每帧只存一份坐标。早期控制文件、平铺的 core 原子列表和 `wren-geometry/1` 归档仍可使用。新模块配合平铺列表时，每个同类型分子的 core 对应一个 `fragment_1`。

## 类型怎样绑定

GROMACS 默认将区块名与 TPR 的分子类型名精确匹配。使用自定义名称时可写 `topology-type`。可用 `molecule-ids` 将一个区块显式分配给提取器的分子编号，支持逗号、空格和闭区间，例如 `1-50,73`。显式编号优先；含编号的区块只作用于指定编号。一个分子只能归属一个类型，每个实际分子都必须有定义。归档保留区块名称。LAMMPS data 的 molecule-ID 标识分子实例，atom type 标识原子类型；多种分子用显式 molecule-ID 分组。

```text
$MOL_A# 本例中 TPR 的实际分子类型
topology-type = e_006_ether_12-17_0_neu
fragment_1 = "3 4 5 6 7 8 9 10 11 12 13 21 22 23 24 25 33 34 35 36 37 38 39 40 43 44 45 46 47 48 49 50"
fragment_2 = " "
$end

$MOL_B
fragment_1 = ""
fragment_2 = ""
$end
```

`fragment_N` 的编号 N 由使用者给定，每个区块内唯一。值是从 1 开始的分子**局部**原子编号。空片段不产生片段实例。一个类型的片段全部留空时，其分子仍有完整坐标和自身的单体环境，也可进入其他 QM 的 MM 环境；它不产生 core dimer 或片段对。类型不同可以有不同的原子数，类型相同需保持元素和局部原子顺序一致。各片段可共享原子，合并 core 时去重；同分子同镜像的重叠片段之间最近距离为零。几何模块允许带电分子，后续量化任务需单独确定 QM 电荷和自旋。

## 控制文件与筛选

```text
$get_dimers_monomers_fragments
do = 1
tpr = ../anneal_a.tpr
gro = ../anneal_a_fix.gro
xtc = ../anneal_a.xtc
fragment-file = core.txt
frame = -1
frame_step = 20
dimers_cutoff = 6
fragments_cutoff = 6
monomers-qmmm-cutoff = 6
dimers-qmmm-cutoff = 6
format = hdf5
output = mol
$end
```

四个距离都以 Å 计，判定均为严格小于。每帧先展开跨边界分子，再保留整分子镜像的整数平移，坐标换算为 `xyz + image @ cell`。

| 记录 | 参加距离计算的原子 | 阈值及默认值 |
|---|---|---|
| 分子 dimer | 两个不同分子各自全部非空片段的原子并集。每个符合条件的分子对镜像只存一次。 | `dimers_cutoff`，默认 6 |
| 片段对 | 两个独立片段各自的原子，保留同分子内部、不同分子之间及周期镜像接触。排除同一片段与自身原位的配对。 | `fragments_cutoff`，默认继承 `dimers_cutoff` |
| 单体 MM | 完整单体与完整邻居分子 | `monomers-qmmm-cutoff`，默认 12 |
| dimer MM | 任一完整 QM 分子与完整邻居分子的最近距离，统一到第一个 QM 的晶胞，合并后排除这两个 QM 镜像。 | `dimers-qmmm-cutoff`，默认继承 `monomers-qmmm-cutoff` |

两个 MM 阈值可以任意一大一小。实现用两者的较大值搜索候选整分子镜像，再按各自阈值分别筛选。旧的 `format = xyz` 布局只用于原有提取；新片段表需要 HDF5。

## HDF5 对照表

`frames`、`geometry/positions` 和原子拓扑沿用 v1 。新增 `topology/molecule_type`，顺序与 `topology/molecule_id` 一致。

| 路径 | 数据与索引 |
|---|---|
| `neighbors/frame_id` | 与 `frames/id` 指向同一数据集，列出保存的原始帧号。 |
| `neighbors/core_type`、`core_type_ptr`、`core_local_atom_numbers_one_based` | 每种类型的合并 core。第 t 个类型对应局部原子编号切片 `ptr[t]:ptr[t+1]`。 |
| `neighbors/cluster` | 每个完整单体一行。按 `frame_ptr`、`mm_ptr` 读各帧的 QM ID、MM 分子 ID、镜像及全原子最近距离。`neighbors/monomer` 为同一对象的兼容链接。 |
| `neighbors/dimer` | 每个分子对镜像一行。含 `qm_mol_id`、`qm_b_image`、core 最近原子距离和质量中心距离、该 dimer 自己的 MM 索引与距离。两张 MM 表各自带 `mm_cutoff_angstrom` 属性。 |
| `neighbors/one_fragment` | 固定片段目录含 `id`（全局片段 ID，从 1 开始，跨帧稳定）、`mol_id`、`number`（即本分子内的 N）、`atom_ptr`、`local_atom_numbers_one_based`。`frame_ptr` 与 `fragment_id` 给出每帧的全部片段。 |
| `neighbors/two_fragment` | 每帧按 `frame_ptr` 定界。每行存 `fragment_id[R,2]`、`mol_id[R,2]`、`b_image[R,3]`、`min_angstrom`、`same_molecule` 和 `intramolecular`。B 的镜像相对于 A。 |

`same_molecule` 表示两个片段的父分子编号相同。`intramolecular` 进一步要求属于同一个物理分子副本，即父分子编号相同且 B 镜像为零。因此同一分子的周期副本可标成 `same_molecule=True, intramolecular=False`。片段编号和分子编号均须按身份读取；所有 `*_ptr` 均为零基、右端不含的数组偏移。

## 可复现的混合体系示例

在 Wren 仓库根目录运行。这份两帧 LAMMPS 示例包含一个三原子分子、两个二原子分子以及一个无指定片段的离子。第一帧单体 MM 阈值 0.95 Å 下，单体环境均为空；dimer MM 阈值 2.4 Å 下，分子对 7、19 的 MM 成员为分子 31 和离子 44。

```bash
uv run --locked --extra workflow wren examples/fragments/input --resume
```

```python
from wren.workflow.control import load_input
from wren.workflow.dimers import extract_dimers_monomers_fragments
from wren.workflow.hdf_archive import read_fragment_frame

control = load_input("examples/fragments/input")
settings = control.sections["get_dimers_monomers_fragments"]
archive = extract_dimers_monomers_fragments(settings, resume=True)
frame = read_fragment_frame(archive, frame=0)
for pair in frame["two_fragment"]:
    print(pair["fragment_id"], pair["mol_id"], pair["b_image"], pair["intramolecular"])
# [1, 2] [7, 7] [0, 0, 0] True
# [2, 3] [7, 19] [-1, 0, 0] False
```

分子类型解析和归属校验见 `src/wren/workflow/fragments.py`，整分子接触与 MM 环境合并见 `dimers.py`，逐帧坐标与片段关系写入见 `hdf_archive.py`。对应的独立周期枚举测试在 `tests/test_typed_fragments.py`。
