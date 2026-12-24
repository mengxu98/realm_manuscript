# REALM 定稿分析复现说明

## 数据与结论

- 本机分析根目录为 `realm_manuscript`，当前表格在 `results/final_validation`，主图和补图在 `figures/`。早期筛查和匹配簇数分析仍在 `results/region_recovery`。历史表的 CLARIM 对应 REALM，CLARIM-Open 对应初始嵌入。
- 远端重放需使用独立空工作目录（通过 `REALM_DATA_ROOT`、`REALM_REGION`、`REALM_OUT_DIR` 指定数据、前次缓存与基准汇总路径），不在已完成目录内重放。
- HBRC1 和 Br5292 用于开发。另 16 张切片来自 10 位供体，均已在以前的研究中查看。自动选择分辨率时，9 位有小类别的供体均改善，但大区拆分增加。限制到双方共同可达簇数后，小类别优势消失。供体等权，主比较校正 7 项，外部比较校正 16 项。空单元格表示不可计算或无相应输出。
- `decision.md` 是开发运行启动后、读取开发得分前记录的内部选择规则，未经公开预注册。6 项候选中没有一项同时通过两位开发供体的要求。`make_variant.py` 只在隔离目录生成实验实现。`guard.py` 的单簇检查及局部搜索均保留为探索性对照。未更新软件包默认参数。
- 结直肠癌采用一个病例的整片与 32 个区块。区块共用全片基因选择，不能代替独立病例。MERFISH、seqFISH、Xenium 评价细胞身份，详见 [输入说明](../../../data/README.md)。空间块留出标记基因只验证同一切片内的预测，未独立验证新边界。

## 使用现有结果

在分析仓库根目录，使用装有 NumPy、pandas、SciPy、Matplotlib 的 Python 环境。绘图需要可由 Matplotlib 找到的 Arial。核验脚本不写入结果。后两步分别重建汇总和图件，重建前请在独立副本中运行。

```sh
python -B code/benchmarks/final_validation/verify_results.py
python -B code/benchmarks/final_validation/summaries.py
python -B code/benchmarks/final_validation/figures.py simulate scaling biology
python -B code/benchmarks/final_validation/verify_results.py
```

本地 `fetch.py` 支持复用已下载的完整压缩包并校验文件大小与 gzip 完整性。重新生成的时间、内存、浮点数和 PNG/PDF 元数据可能不同。

## 从上游输入重放

1. 使用 [区域恢复实验说明](../region_recovery/README.md) 核对 21 个输入、两个清单、确认缓存、`observed.py` 和 `score.py`。早期的 `matched.py` 仅提供 `shared_k` 结果。主文指定簇数的 K-means 和 GMM 来自统一的 `endpoints.py`，与早期试验的初始化设置不同。
2. 计算端使用 Linux、C++17/OpenMP 及标准 Python 3.10 / R 4.4 环境（NumPy 1.26.4，SciPy 1.15.3，scikit-learn 1.7.0，igraph 0.11.9，leidenalg 0.10.2，核对 `results/region_recovery/versions.txt`）。需要 R Banksy 1.9.1 和 SpatialExperiment，设置 15 邻居、关闭 AGF。使用 [GraphPCA 单样本源码](https://github.com/YANG-ERA/GraphPCA/blob/cd31f3002863f3b8fb53b30aa14603bd29ef72dd/GraphPCA/gpca.py) 和 CellCharter 0.3.5 wheel 中的邻域聚合函数。后者仅测聚合步骤。GraphST、STAGATE 和 SEDR 读入已保存的官方实现结果，没有重新训练。
3. 在独立空工作目录下只复制本目录的 Python、R、shell 文件及 `decision.md`，通过环境变量指定代码与数据根目录。检查 CPU、内存、网络、空间和现有作业。`bash replay.sh` 会拒绝已有 `out`。可事先将已核验的 `crc/binned_outputs.tar.gz` 和 `crc/annotation.csv` 复制到新目录相同位置，避免再次下载约 16 GB。
4. `verify.py` 负责能量、导数和回滚。`optimize.py` 与 `select_model.py` 负责开发。`benchmark.py`、`endpoints.py`、`stability.py` 和 `reexport.py` 生成对照、稳定性与更正的残差。`controls.py`、`guard.py` 和 `biology.py` 分别分析消融与模拟、单区检查与局部扫描、留出标记。`extension.py`、`colon.py`、`whole.py` 和 `maps.py` 生成扩展结果、整片评估和绘图输入。
5. 将 `out/` 中的结果表与 `colon_map.npz` 导入本机分析仓库的独立副本。保留 `results/benchmark_runs`、`results/spatial_benchmark` 和 `results/region_recovery`。在同级放置 `py-realm` 和 `realm`，编译并安装这两份本地包，确认 `python` 与 `Rscript` 能加载对应版本后运行 `python -B code/benchmarks/final_validation/parity.py`。它比较 5 个种子、有无坐标两种条件下的距离、旋转对齐误差和收敛指标。R 包和 Python 包的初始化及近邻构图存在差异。最后按上节重建统计和图件。
