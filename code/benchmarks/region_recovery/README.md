# REALM 区域恢复与错误拆分实验

这是独立的分析入口。正式软件包、历史基准、投稿图件及求解器源码保持原样。所有新结果位于分析仓库的 `results/region_recovery/`。远端重放需在独立空工作目录进行，其中保存逐轮嵌入、评分明细、依赖源码、模拟记录和运行日志。

## 输入与分组

- 输入切片清单见 `data/manifests/` 中的两个 manifest 文件，共覆盖本轮使用的 21 个 H5AD。
- HBRC1 和 Br5292 共 5 张切片用于开发。历史比较包含 HER2st 八位供体及 Br5595、Br8100 共 16 张切片。历史组已经被多次查看，不承担新测试集的作用。候选方案只在开发集与模拟中试验。
- 每张切片固定 11、19、29、41、53 五个种子。真实数据先在切片内平均，再在供体内平均，最后供体等权。缺少目标的切片在该项上记为缺失。预实验均值表中的 seed、replicate 等编号列只随数值列聚合，没有统计解释。
- 图、表示和候选边界计算只使用已有高变基因与坐标。标签用于评分、历史覆盖统计和明确标注的已知 K 对照。保留的非高变基因未用于本次开发。

## 复现路径

另建空任务目录，复制本目录程序以及 `data/manifests` 下的 manifest 文件。使用与原实验相同的 Linux、编译器及环境，通过环境变量指定原始结果与数据路径，不要在已经完成的目录直接重放。

```bash
mkdir readouts
export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export REALM_ROOT=/path/to/realm_manuscript
export REALM_DATA_ROOT=/path/to/data
export PYTHONPATH="$REALM_ROOT/code/functions:$REALM_ROOT/code/methods"
bash capture.sh
python -Bu score.py
python -Bu summarize.py
bash replay.sh
```

capture.sh 使用 OpenMP 4 线程和 BLAS 1 线程，先生成独立的 observed.py 并编译复制的 C++ 源文件。根目录 cache、scores 及初次评分是环境敏感性对照。replay.sh 在 confirm 子目录以 OMP、MKL、OpenBLAS 各 4 线程重放，逐项核对既有 420 条记录，再运行开发实验。两个环境不能混合汇总，差异来源尚未单独归因。replay.sh 将实际分步执行的命令整理成顺序执行入口，不会复用既有 confirm 目录。部分运行按单个任务缓存，修改方法或环境后应使用新目录。

- `confirm/readouts/` 对应本机 primary。根目录 readouts 中首次评分的四张敏感性表对应本机 sensitivity，其他新增实验表放在本机结果根目录。versions.txt 记录两个环境的关键版本。
- history.patch 只记录嵌入。gate.patch 在独立副本上调整边权更新提议，保留原有能量验收。fixed.patch 将固定边权与取消图耦合分开。原模块开关和这些复制文件分开维护。
- score.py 以六个历史分辨率和余弦轮廓系数选取自动分区。第 0、7 轮额外扫描 12 个分辨率，另设已知 K 的 Leiden 对照。锁定分辨率和固定簇数是不同对照。matched.py 对每个切片和种子在两轮共有的每个 K 内分别取最高轮廓系数，再对共有 K 等权平均，无交集的组合不填补。K-means、对角 GMM 和 Ward 直接给定参考 K。consensus.py 在开发集改用第 7 轮或第 1 至 7 轮预测簇数的中位数。
- pilot.py 比较静态、末轮、早停、两步扩散校正、双基因视角边权限制与均值匹配的统一限制。mechanism.py 测试 B0 至 B4、关闭耦合、子空间置信度、软初始化、协方差收缩及延长至第 12、16 轮。延长试验先校验前八个表示与原记录一致。
- boundary.py 仅在训练高变基因内作 75/25 划分。用额外保留的 25% 计算相邻簇跨界距离与同侧距离差，分别在阈值 0 和 1 下迭代合并。标准化差值是启发式证据，空间边并不独立。只和同一张表的 original 比较。
- local_scan.py 去除坐标线性趋势，以含自身的 16 近邻间平均余弦相似度与 19 组置换比较。null_check 在整体均值与极大值均未超过相应置换最大值时允许只有一个簇。local 进一步在大簇内检测超过置换 99% 分位且包含极值核心的连通块，按大小限制后拆分。当前实现使用稠密 Gram 矩阵，适用于小规模诊断。置换未校正空间自相关，不作为正式显著性检验。
- persistence.py 在开发集第 4、7 轮分别复核候选岛。inside 要求至少 5 条空间外缘边，至少 80% 的外缘边另一端来自同一原始簇。stable 要求其余四个种子中至少三个种子各有一个交并比达到 0.5 的候选岛。both 取两个条件的交集。该筛查在查看 local_scan.py 的失败结果后提出，未参与已完成的 720 次模拟。种子重复无法替代独立表达或病理验证。
- screen.py 固定 2,500 个测点和 500 个基因，6 类场景各 12 个条件，每个条件 10 次独立模拟。场景 S1、S2、S3、S6 分别为单岛、细条、同类双岛、嵌套弱亚区。目标共 6、12、25、50、125、250 个点，两档对数效应为 0.65 和 1.10，S6 改用 0.45 和 0.75，另报告粗、细两套真值。S4 用六种幅度与线性或余弦梯度，S5 用六种随机噪声点数与两种扰动强度。每个实例只用一组算法种子，四个输出共享输入。模拟覆盖相关潜因子、深度波动与 Gamma-Poisson 计数。不得与 pilot 的 18 个预实验合并。
- reference.py 在配备 R 4.4 的环境中另行运行，依赖 R Banksy 1.9.1、SpatialExperiment、[GraphPCA 单样本源码](https://github.com/YANG-ERA/GraphPCA/blob/cd31f3002863f3b8fb53b30aa14603bd29ef72dd/GraphPCA/gpca.py) 存为 gpca.py，以及 packages/cellcharter-0.3.5-py3-none-any.whl。GraphPCA 使用 exact 模式，Banksy 关闭 AGF 并分别使用 0.2 和 0.8。CellCharter 仅取上游邻居聚合函数，对裁去最长 1% 边的 Delaunay 图做 0 至 3 跳聚合。六张切片均使用统一的 Leiden 评测，结果仅用于实现敏感性核查。环境、预处理与聚类设置可能共同影响差异。

## 指标与本机核查

legacy12 延用无小类时退回最小两类的规则，strict12 和 rare5 分别仅计占比不超过 12% 和 5% 的真类。按最大重叠匈牙利匹配计算类别 F1，未配对真类记零。S1、S6 细标签中 strict12 只有单个目标类。空间图以最近邻距离中位数的 1.35 倍为半径。同一真标签的连通区域含至少 5 个点且不超过整张切片 5% 时才进入 island_iou。对每个真区域取最佳预测连通块 IoU，允许多个真区域匹配同一个预测连通块。island_hit 采用 IoU 至少 0.5。大类占比至少 25%，large_kept 是其中保留在最大相交预测簇中的比例。split 和 merge 分别为 H(预测|真实) 和 H(真实|预测)，均使用自然对数。false_cut 是真实类内部邻接边被切开的比例。

本机将小表按上述目录收齐后，在分析仓库根目录执行以下命令。图件仅供诊断，不替换论文图件。绘图需要 Arial、NumPy、pandas 和 Matplotlib。

```bash
python3 -B code/benchmarks/region_recovery/compare_reference.py
python3 -B code/benchmarks/region_recovery/audit.py
python -B code/benchmarks/region_recovery/diagnostics.py
python -B code/benchmarks/region_recovery/screen_analysis.py
```

trajectory 的 A 面板分别统计有相应真类或连通块的供体，B 面板使用全部 10 位历史供体。C 面板为有小连通区域的 9 位供体。D 面板中 Shared K 只用两轮真实出现的共有簇数，Exact Leiden、K-means、GMM 和 Ward 使用参考 K。changes.tsv 为供体配对自助法的描述性区间，donor_influence.tsv 为逐供体剔除分析。screen_contrasts.tsv 在每个模拟条件内成对重抽 10 次重复，再平均各条件，给出 2,500 次重采样的百分位区间。模拟中不符合面积门槛的区域不计入 IoU，结果均需与有效实例数一同解释。
