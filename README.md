# 复合材料相场断裂 ChebyKAN DEM 算例

本包提供 51 个可单独启动的 DEM 工况、18 个固定三角网格，以及各工况的材料参数和加载设置。以下命令均在解压后包含 `run_case.py` 和本 README 的目录中执行。表中的命令可直接复制到算例平台的终端。

## 1. 准备环境和检查输入

在算例平台选择带 NVIDIA GPU 的 Linux 镜像。建议使用 Python 3.10 或更新版本，PyTorch 沿用平台镜像提供的 CUDA 版本。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python run_case.py --list
```

如果 CUDA 检查显示 `True`，可以先执行以下两条命令。`--check` 会读取实际网格并检查能量和梯度，然后退出。界面板还会检查 B 样条系数初始化及驱动力罚能是否为零。

```bash
python run_case.py sent-45 --check
python run_case.py interface-weak --check
```

计算默认使用 CUDA。需要在本机检查输入时，可以加 `--device cpu`。只想查看工况会调用哪个脚本、读取哪个网格，可以加 `--dry-run`。

## 2. 主算例

`bash run_platform.sh main` 按顺序运行下表 13 个工况。铺层验证和返修对照组分别启动，见后续小节。

| 算例 | 单独运行命令 | 配置 |
| --- | --- | --- |
| SENT 30° | `python run_case.py sent-30` | 30° 宽缺口网格，β = 300 |
| SENT 45° | `python run_case.py sent-45` | 45° 宽缺口网格，β = 300 |
| SENT 60° | `python run_case.py sent-60` | 60° 宽缺口网格，β = 300 |
| SENT 90° | `python run_case.py sent-90` | 90° 宽缺口网格，β = 300 |
| 圆孔板 0° | `python run_case.py openhole-0` | 名义网格尺寸 0.15 mm |
| 圆孔板 15° | `python run_case.py openhole-15` | 名义网格尺寸 0.15 mm |
| 圆孔板 30° | `python run_case.py openhole-30` | 名义网格尺寸 0.15 mm |
| 圆孔板 45° | `python run_case.py openhole-45` | 名义网格尺寸 0.15 mm |
| 圆孔板 60° | `python run_case.py openhole-60` | 名义网格尺寸 0.15 mm |
| 等面积圆孔 | `python run_case.py hole-C` | 位移增量 0.005 mm |
| 等面积三角孔 | `python run_case.py hole-T` | 位移增量 0.005 mm，用于力–位移曲线 |
| 等面积方孔 | `python run_case.py hole-S` | 位移增量 0.005 mm |
| 弱界面板 | `python run_case.py interface-weak` | 局部 B 样条增强，驱动力罚项关闭 |

也可按类运行 `bash run_platform.sh sent`、`bash run_platform.sh openhole` 或 `bash run_platform.sh hole-shapes`。圆孔板工况名称中的角度从竖直方向量起，配置文件中的 `theta_x_deg` 从全局 x 轴量起。例如，`openhole-30` 对应 `theta_x_deg = 60.0`。

弱界面板使用论文图 15 的网格（15,515 个节点、30,736 个 T3 单元），矩形缺口长 0.10 mm、宽 0.01 mm。入口已选定 B 样条增强和关闭罚项的配置，直接运行表中的命令即可。其余工况采用名义断裂能和动态驱动力罚项，参考损伤系数为 0.9。


## 3. 参数敏感性分析

### SENT 45° 的 β 分析（图 9）

四个工况共享右上扇区加密的宽缺口网格。整组运行命令为 `bash run_platform.sh beta`。

| β | 单独运行命令 |
| --- | --- |
| 1 | `python run_case.py beta-1` |
| 10 | `python run_case.py beta-10` |
| 100 | `python run_case.py beta-100` |
| 300 | `python run_case.py beta-300` |

### 圆孔板 30° 的加载增量分析（图 16）

整组运行命令为 `bash run_platform.sh loading`。工况名称中的数字沿用图中标签。实际规定的加载序列见下表，求解器达到工况的掉载停止条件时可能提前结束。

| 图中标签 | 规定位移序列 | 单独运行命令 |
| --- | --- | --- |
| 1 | 一步加载至 0.600 mm | `python run_case.py loading-label1` |
| 3 | 10 个增量，每步 0.200 mm | `python run_case.py loading-label3` |
| 6 | 20 个增量，每步 0.100 mm | `python run_case.py loading-label6` |
| 9 | 30 个增量，每步约 0.066667 mm | `python run_case.py loading-label9` |
| 15 | 50 个增量，每步 0.040 mm | `python run_case.py loading-label15` |
| 23 | 80 个增量，每步 0.025 mm | `python run_case.py loading-label23` |
| 35 | 120 个增量，每步约 0.016667 mm | `python run_case.py loading-label35` |

### 圆孔板 30° 的长度尺度分析（图 17）

整组运行命令为 `bash run_platform.sh length`。

| 正则化长度 ℓ（mm） | 单独运行命令 |
| --- | --- |
| 0.200 | `python run_case.py length-0.2` |
| 0.300 | `python run_case.py length-0.3` |
| 0.416 | `python run_case.py length-0.416` |
| 0.800 | `python run_case.py length-0.8` |
| 1.200 | `python run_case.py length-1.2` |

### 圆孔板 30° 的网格敏感性分析（图 18）

整组运行命令为 `bash run_platform.sh mesh`。

| 名义网格尺寸（mm） | 单独运行命令 |
| --- | --- |
| 0.10 | `python run_case.py mesh-0.1` |
| 0.15 | `python run_case.py mesh-0.15` |
| 0.20 | `python run_case.py mesh-0.2` |
| 0.30 | `python run_case.py mesh-0.3` |
| 0.50 | `python run_case.py mesh-0.5` |
| 0.80 | `python run_case.py mesh-0.8` |
| 1.20 | `python run_case.py mesh-1.2` |
| 2.00 | `python run_case.py mesh-2` |

`bash run_platform.sh sensitivity` 会依次执行本节四组。网格、长度尺度、加载增量三组沿用归档的敏感性分析网络设置。

## 4. 历史场、网络尺寸和初始化对照

### SENT 45° 的历史场定义（图 B1）

两项使用同一张 SENT 45° 主算例网格和 β = 300。整组运行命令为 `bash run_platform.sh history`。

| 历史场取法 | 单独运行命令 |
| --- | --- |
| 纤维拉伸、基体拉伸、剪切分别取历史最大值，再求和 | `python run_case.py sent-45-modal-history` |
| 每步先求三项之和，再取历史最大值 | `python run_case.py sent-45-total-history` |

### 圆孔板 30° 的网络尺寸（图 20）

三个工况使用同一 0.15 mm 网格、三阶切比雪夫多项式和同一随机种子。整组运行命令为 `bash run_platform.sh network`。

| 网络各层宽度 | 单独运行命令 |
| --- | --- |
| 2–64–64–32–3 | `python run_case.py openhole-30-net-small` |
| 2–128–128–64–3 | `python run_case.py openhole-30-net-mid` |
| 2–128–128–128–64–3 | `python run_case.py openhole-30-net-large` |

### 圆孔板 30° 的初始化（图 19）

五个工况使用相同的 `2–128–128–64–3` 网络。种子 1234 与上面的网络尺寸组共用同一工况。整组运行命令为 `bash run_platform.sh initialization`。如果该工况已经运行过，在整组命令后加 `--resume`，即可复用已完成的计算。

| 随机种子 | 单独运行命令 |
| --- | --- |
| 1234 | `python run_case.py openhole-30-net-mid` |
| 2026 | `python run_case.py openhole-30-seed-2026` |
| 7 | `python run_case.py openhole-30-seed-7` |
| 42 | `python run_case.py openhole-30-seed-42` |
| 31415 | `python run_case.py openhole-30-seed-31415` |

图 21 的五个 DEM 计时工况对应第 2 节的 `openhole-0` 至 `openhole-60`。计时统计采用这些工况各自生成的加载步记录。

## 5. 查看结果和断点续算

默认汇总目录为 `results/`，每个工况直接位于 `results/<工况名>/`。例如，运行 `python run_case.py sent-45` 后进入 `results/sent-45/` 即可查看。

| 文件 | 内容 |
| --- | --- |
| `force.csv` | 本次计算生成的逐步反力、加载位移和相关诊断量 |
| `step_*.npz` | 各加载步接受后的位移与损伤等场数据 |
| `damage_final.png` | 计算完成后生成的最终相场云图 |
| `checkpoint.pt` | 断点及优化器状态 |
| `run.json` | 本次工况配置及网格和代码的校验信息 |

例如，先算到第 10 步，再从相同结果目录续算：

```bash
python run_case.py sent-45 --until-step 10
python run_case.py sent-45 --resume
```

如果整组计算中途停止，执行 `bash run_platform.sh main --resume`。脚本会跳过已完成工况，从已有状态继续中断的工况，并启动还没运行的工况。续算时保持原来的结果路径、配置和设备环境。重新测试时可以指定新目录：

```bash
python run_case.py sent-45 --output /output/sent45_trial2
bash run_platform.sh main --results-root /output/dem_paper_results
```

## 6. 代码入口和参数位置

表中的命令都从 `run_case.py` 启动。它按 `cases.json` 把工况交给对应的求解脚本，并设置网格、种子和输出路径。通常直接运行表中的命令即可。

| 工况 | 实际执行的求解入口 | 材料与加载配置 |
| --- | --- | --- |
| SENT 主算例、铺层 A1 | `solvers/standard/run_paper.py` | `solvers/standard/paper_cases.json` |
| 等面积孔及三角孔细化 | `solvers/holes/run_paper.py` | `solvers/holes/paper_cases.json` |
| 圆孔板主算例、参数与算法对照 | `solvers/studies/run_paper.py` | `solvers/studies/paper_cases.json` |
| 铺层 A3 | `solvers/studies/run_material_chart.py` | `solvers/studies/paper_cases.json` |
| 弱界面板 | `solvers/interface/run_paper.py` | `solvers/interface/paper_cases.json` |

每个配置中的 `load_mm` 是规定的加载位移序列。需要修改加载步数或最大位移时，在对应的 `paper_cases.json` 中编辑该工况的 `load_mm`，并用新的输出目录启动。`meshes/` 保存 `.msh` 文件，`mesh_manifest.json` 记录网格的节点数、三角单元数和 SHA-256。

SENT 30°、45° 和验证 A1 使用现存的常规训练模块，网格、材料和加载沿用归档设置。三个早期运行记录中的训练模块与现在打包的版本有差异，重算时的训练轨迹和实测耗时可能有所不同。
