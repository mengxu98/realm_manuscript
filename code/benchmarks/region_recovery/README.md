# REALM 区域恢复与错误拆分实验

早期拟合流程依赖已停用的实验实现和当时的缓存。历史脚本可在分析仓库的 `81351b8` 快照中查阅，单独检出该版本无法还原全部依赖。当前复现入口见[仓库说明](../../../README.md)。

## 输入与分组

- 输入切片清单见 `data/manifests/` 中的两个 manifest 文件，共覆盖本轮使用的 21 个 H5AD。
- HBRC1 和 Br5292 共 5 张切片用于开发。历史比较包含 HER2st 八位供体及 Br5595、Br8100 共 16 张切片。历史组已经被多次查看，不承担新测试集的作用。候选方案只在开发集与模拟中试验。
- 每张切片固定 11、19、29、41、53 五个种子。真实数据先在切片内平均，再在供体内平均，最后供体等权。缺少目标的切片在该项上记为缺失。预实验均值表中的 seed、replicate 等编号列只随数值列聚合，没有统计解释。
- 图、表示和候选边界计算只使用已有高变基因与坐标。标签用于评分、历史覆盖统计和明确标注的已知 K 对照。保留的非高变基因未用于本次开发。

## 历史对照

- `confirm/readouts/` 对应本机 primary。根目录 readouts 中首次评分的四张敏感性表对应本机 sensitivity，其他新增实验表放在本机结果根目录。versions.txt 记录两个环境的关键版本。
- score.py 以六个历史分辨率和余弦轮廓系数选取自动分区。第 0、7 轮额外扫描 12 个分辨率，另设已知 K 的 Leiden 对照。锁定分辨率和固定簇数是不同对照。matched.py 对每个切片和种子在两轮共有的每个 K 内分别取最高轮廓系数，再对共有 K 等权平均，无交集的组合不填补。K-means、对角 GMM 和 Ward 直接给定参考 K。历史共识对照在开发集改用第 7 轮或第 1 至 7 轮预测簇数的中位数。
- 历史参考对照在配备 R 4.4 的环境中另行运行，依赖 R Banksy 1.9.1、SpatialExperiment、[GraphPCA 单样本源码](https://github.com/YANG-ERA/GraphPCA/blob/cd31f3002863f3b8fb53b30aa14603bd29ef72dd/GraphPCA/gpca.py) 存为 gpca.py，以及 packages/cellcharter-0.3.5-py3-none-any.whl。GraphPCA 使用 exact 模式，Banksy 关闭 AGF 并分别使用 0.2 和 0.8。CellCharter 仅取上游邻居聚合函数，对裁去最长 1% 边的 Delaunay 图做 0 至 3 跳聚合。六张切片均使用统一的 Leiden 评测，结果仅用于实现敏感性核查。环境、预处理与聚类设置可能共同影响差异。

当前 `reference.py` 提供 GraphPCA、CellCharter 和 Delaunay 邻接图的适配函数，供统一协议重放与扩展分析导入。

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
