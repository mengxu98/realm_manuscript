# 组织分区与独立切片预测

本目录对应补充材料 S12。每行是一次分区或汇总结果。候选方案仅改变供聚类用的表示，软件包的求解器和默认值保持不变。对照与解释见 [实验设计](design.md)。历史队列用于比较组织分区，独立的皮肤鳞状细胞癌队列用于检验留出特征的空间预测。

## 从源数据复算

在独立副本内保留 `results/balance/{history,prepare,external}.tsv`、`results/final_validation/endpoints.tsv` 及本目录。可将 Source Data 中的 results 放到分析副本根目录。运行 `python -B code/benchmarks/balance/report.py`。依赖 NumPy 和 pandas。汇总前检查初始嵌入及原 REALM 的 210 个自动聚类结果，以及外部各方法的共同簇数和坐标对照。先在切片内平均种子，再在患者内平均切片，最后患者等权。共享簇数在每个切片和种子内先对共同可达的簇数求平均。以 4142 为种子重抽供体 20,000 次，四名患者的区间只作描述。

- `history.tsv` 包含五种表示、十二个分辨率、五个种子和二十一张切片。自动聚类在 S7 原六个分辨率内按余弦轮廓系数选择。auto_stability 是同一张切片十个种子对的平均 ARI，在该切片的各行重复记录。
- `external.tsv` 包含九种表示、两种聚类方式、五个种子和十二张切片。auto 是各自自动选择分辨率的 Leiden。common 使用原 REALM 自动选出的簇数，所有表示采用 15 次初始化的 k 均值。每个分区都与相同簇数的坐标 k 均值比较。cut 是所有空间边中跨簇边的比例，独立队列没有分区真值。
- `history_changes`、`external_changes` 和 `paired_runs` 记录相应方法减去原 REALM 的差值。gain_marker、gain_image 为各自相对于相同簇数坐标聚类的增益。每个对照单独配对。

## 从上游输入重放

使用 [定稿分析](../final_validation/README.md) 的环境与快照。在独立空目录运行，勿复用已有分片。将本目录程序复制到新空目录，核对 run.sh 的环境变量和上一轮路径。history.py 读取原 confirm/cache，external.py 使用已编译的求解器、GraphPCA 与 Banksy 1.9.1。prepare.py 需要 Pillow。原始文件和图像均只留在分析端。

```sh
mkdir scc
curl -fLsS --retry 2 -o scc/GSE144240_RAW.tar https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144240/suppl/GSE144240_RAW.tar
tar -C scc -xf scc/GSE144240_RAW.tar --wildcards '*.tsv.gz'
bash run.sh history
bash run.sh prepare
bash run.sh external
python3 -B verify.py
```

对照 scc 目录中的坐标叠加预览核对配准。verify.py 从每个原始分区独立重算两类预测结果。将 history.tsv、prepare.tsv、external.tsv 校验并导入分析副本的 results/balance 后再汇总。不同计算库、线程和近邻并列次序可能改变分区。
