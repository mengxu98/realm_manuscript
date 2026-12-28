# REALM 的组织分区比较

对应正文及补充材料 S11、附表 S6 和附图 S8。使用 [S7–S10 的输入和算法](../final_validation/README.md)。本次没有增加独立供体。[实验设计](design.md) 区分了原计划与观察拆分熵结果后增加的空间误切率敏感性分析。没有用配对时的标注为实际算法选分辨率。

## 从汇总数据复算

在独立分析副本内保留 `results/structure/{scan,paired}.tsv`、`results/final_validation/{references,endpoints,ablations}.tsv`、`results/region_recovery/matched_donors.tsv` 和本目录。可使用 Source Data 里的 results 目录。在分析根目录运行以下两条命令，依赖 NumPy、pandas、SciPy 和装有 Arial 的 Matplotlib。

```sh
python -B code/benchmarks/structure/summarize.py
python -B code/benchmarks/structure/figure.py
```

汇总前检查 880 个既有自动聚类结果和匹配簇数的供体均值。输出 `results/structure/{pairs,donors,summary}.tsv` 及 `figures/structure/structure.{pdf,png}`。先匹配切片和种子，在每次运行内平均分区对后依次平均种子、切片和供体。以 7141 为种子进行 20,000 次供体配对自助抽样。图中各行独立配对。表 S6 的 other 为 Initial，right 为初始，left 为迭代后。误切和漏切按比例存储。规则 path 的 right 为最终状态选择，left 为八轮平均轮廓系数选择。后者仅改变 4/80 次选择，保留为探索性分析。

## 从嵌入及输入重放

在新空目录中放入 scan.py、paired.py、run.sh 和 paired.sh，依次执行 `bash run.sh` 和 `bash paired.sh`。沿用 final_validation 运行说明中已有的环境和编译产物。设置 REALM_REGION 指向含 confirm/cache、confirm/scores 和 score.py 的区域分析快照，REALM_FINAL 指向含 refs、benchmark.py、experimental.py 和编译产物的定稿分析快照，REALM_ROOT 指向分析代码根目录，REALM_PYTHON 指向解释器。默认路径见两个入口。每个入口同时使用至多 8 个进程。不要在已完成的目录内重跑或混用分片。

scan.tsv 包含 10,560 行，初末状态来自区域分析快照，GraphPCA、PCA 及 BANKSY 沿用原参考设置。首轮扫描的五种消融使用单线程 BLAS，部分分区随线程配置改变。为复现原配置，paired.tsv 的 5,760 行包含同为双线程 BLAS、双线程 OpenMP 的完整模型和五种消融。所有消融比较均来自该表内部，参照模型也使用这一表中的 full。其余比较使用 scan.tsv。旧的单线程消融行保留用于数值核验。结果表按实际产生的分区匹配，不能将不同对照的 REALM 均值直接互减。
