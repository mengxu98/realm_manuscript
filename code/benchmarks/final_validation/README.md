# REALM 历史对照分析复现说明

早期拟合流程依赖已停用的实验实现和当时的缓存。历史脚本可在分析仓库的 `81351b8` 快照中查阅，单独检出该版本无法还原全部依赖。当前复现入口见[仓库说明](../../../README.md)。

## 数据与结论

- 本机分析根目录为 `realm_manuscript`，该轮表格在 `results/final_validation`，主图和补图在 `figures/`。早期筛查和匹配簇数分析仍在 `results/region_recovery`。历史表的 CLARIM 对应 REALM，CLARIM-Open 对应初始嵌入。
- 远端重放需使用独立空工作目录（通过 `REALM_DATA_ROOT`、`REALM_REGION`、`REALM_OUT_DIR` 指定数据、前次缓存与基准汇总路径），不在已完成目录内重放。
- HBRC1 和 Br5292 用于开发。另 16 张切片来自 10 位供体，均已在以前的研究中查看。自动选择分辨率时，9 位有小类别的供体均改善，但大区拆分增加。限制到双方共同可达簇数后，小类别优势消失。供体等权，主比较校正 7 项，外部比较校正 16 项。空单元格表示不可计算或无相应输出。
- `decision.md` 是开发运行启动后、读取开发得分前记录的内部选择规则，未经公开预注册。6 项候选中没有一项同时通过两位开发供体的要求。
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

## 当前公开接口核查

当前公开接口检查单独验证近邻图和 5 个种子、有无坐标、显式及自动参数下的 20 组拟合。两端独立运行，使用同一台机器上的二进制输入。以下命令从分析仓库根目录执行，目标目录须尚不存在。

```bash
python -B code/benchmarks/final_validation/parity.py prepare /path/to/new-check
Rscript --vanilla code/benchmarks/final_validation/parity.R /path/to/new-check
python -B code/benchmarks/final_validation/parity.py compare /path/to/new-check
```
