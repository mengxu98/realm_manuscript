# 组织分区与独立切片预测

本目录对应补充材料 S12。每行是一次分区或汇总结果。候选方案仅改变供聚类用的表示，软件包的求解器和默认值保持不变。对照与解释见 [实验设计](design.md)。历史队列用于比较组织分区，独立的皮肤鳞状细胞癌队列用于检验留出特征的空间预测。

## 从源数据复算

在独立副本内保留 `results/balance/{history,prepare,external}.tsv`、`results/final_validation/endpoints.tsv` 及本目录。可将 Source Data 中的 results 放到分析副本根目录。运行 `python -B code/benchmarks/balance/report.py`。依赖 NumPy 和 pandas。汇总前检查初始嵌入及原 REALM 的 210 个自动聚类结果，以及外部各方法的共同簇数和坐标对照。先在切片内平均种子，再在患者内平均切片，最后患者等权。共享簇数在每个切片和种子内先对共同可达的簇数求平均。以 4142 为种子重抽供体 20,000 次，四名患者的区间只作描述。

- `history.tsv` 包含五种表示、十二个分辨率、五个种子和二十一张切片。自动聚类在 S7 原六个分辨率内按余弦轮廓系数选择。auto_stability 是同一张切片十个种子对的平均 ARI，在该切片的各行重复记录。
- `external.tsv` 包含九种表示、两种聚类方式、五个种子和十二张切片。auto 是各自自动选择分辨率的 Leiden。common 使用原 REALM 自动选出的簇数，所有表示采用 15 次初始化的 k 均值。每个分区都与相同簇数的坐标 k 均值比较。cut 是所有空间边中跨簇边的比例，独立队列没有分区真值。
- `history_changes`、`external_changes` 和 `paired_runs` 记录相应方法减去原 REALM 的差值。gain_marker、gain_image 为各自相对于相同簇数坐标聚类的增益。每个对照单独配对。

## 历史数据来源

早期拟合流程依赖已停用的实验实现和当时的缓存。历史脚本可在分析仓库的 `81351b8` 快照中查阅，单独检出该版本无法还原全部依赖。当前复现入口见[仓库说明](../../../README.md)。

保留 `prepare.py` 供整理原始输入，`verify.py` 可在已有历史分区与对应输入的副本中复核预测得分。
