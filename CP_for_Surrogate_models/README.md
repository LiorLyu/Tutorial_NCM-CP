# CP for Surrogate Models（Tutorial）

本目录提供一个训练好的 base 版本 N 型 2 nm GAAFET TCAD 代理模型（Graph Attention Network），以及在其上运行的 Conformal Prediction（CP）经典 baseline。

代理模型的设计原理来自：

> G. Fan, T. Ma, X. Sun, L. Shao and K. L. Low, “Graph Attention Network-Based Unified TCAD Modeling Enabling Fast Design Technology Co-Optimization Through Transfer Learning,” in *IEEE Transactions on Electron Devices*, vol. 72, no. 1, pp. 474–481, Jan. 2025, doi: [10.1109/TED.2024.3493854](https://doi.org/10.1109/TED.2024.3493854).

当前打包的 GNN 为基础版本，训练效果较为简陋，因此，模型存在 uncertainty 的研究空间，请用作后续不确定性量化实验的固定 backbone。

## 目录内容

| 文件 | 说明 |
|------|------|
| `gnn_pack.pt.xz` | 冻结的 N-IV GNN 代理模型打包（预测与标签等；需先解压） |
| `split_config_local_n_iv.json` | 校准集 / 测试集划分（`final_calib` / `test`） |
| `standard_cp.py` | 经典 Split Conformal Prediction baseline |
| `standard_cp_metrics.json` | baseline 评测结果示例 |
| `illustration.png` | 示意说明图 |

## Conformal Prediction 是什么

**CP** 是一种衡量模型 **confidence** 的数学方法：在不依赖强分布假设的前提下，为点预测给出具有有限样本覆盖保证的预测区间，可以在**不重新训练 GNN** 的前提下，仅利用冻结模型的预测与校准集残差来构造区间。

本目录提供的经典算法 baseline 来自：

> J. Lei, M. G’Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, “Distribution-Free Predictive Inference for Regression,” *Journal of the American Statistical Association*, vol. 113, no. 523, pp. 1094–1111, 2018, doi: [10.1080/01621459.2017.1307116](https://doi.org/10.1080/01621459.2017.1307116).

具体实现为 **Split CP（绝对残差）**：在线性 \(I_{\mathrm{d}}\) 上取 \(s_i = |I_i - \hat{I}_i|\)，用校准集分位数 \(q\) 得到等宽区间 \([\max(\hat{I}-q,\,0),\,\hat{I}+q]\)（默认 \(\alpha=0.1\)）。

## 快速运行 baseline

先解压模型打包文件（仓库中为 xz 压缩，约 76 MB）：

```bash
cd CP_for_Surrogate_models
xz -dk gnn_pack.pt.xz   # 得到 gnn_pack.pt
```

```bash
conda activate your_environment
pip install -r requirements.txt
python standard_cp.py
```

默认读取同目录下的 `gnn_pack.pt` 与 `split_config_local_n_iv.json`，并将指标写入 `standard_cp_metrics.json`。

常用参数：

```bash
python standard_cp.py --alpha 0.1 --pack gnn_pack.pt --split split_config_local_n_iv.json --out standard_cp_metrics.json
```

## 改进方向

**在不重新训练 GNN 模型的前提下，请对 CP 方法进行改进。**

可思考的方向包括但不限于：

1. 容易发现 split CP 提出的方法是等宽的，对于 IV 特性（IV 电流的数量特点：跨越很多数量级）有很大的改进空间，但不建议仅仅复现 CQR 和 CHR 等经典论文；
2. 容易发现：目前的 interval width 很宽，能否在 coverage 接近 target coverage 前提下缩短 width?（提醒 coverage 并不是越接近 100 越好）；
3. 如何评价哪些点不确定性高？如何针对性地选择不确定性高的（也就是confidence低的）点？
4. Anything you can think of and make sense;

评估时建议继续沿用本目录的划分与冻结 `gnn_pack.pt`，以保证与 baseline 可比。

## References

```bibtex
@ARTICLE{Fan2025,
  author  = {Fan, G. and Ma, T. and Sun, X. and Shao, L. and Low, K. L.},
  title   = {Graph Attention Network-Based Unified {TCAD} Modeling Enabling Fast Design Technology Co-Optimization Through Transfer Learning},
  journal = {IEEE Transactions on Electron Devices},
  year    = {2025},
  volume  = {72},
  number  = {1},
  pages   = {474--481},
  doi     = {10.1109/TED.2024.3493854}
}

@article{Lei2018,
  author  = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title   = {Distribution-Free Predictive Inference for Regression},
  journal = {Journal of the American Statistical Association},
  year    = {2018},
  volume  = {113},
  number  = {523},
  pages   = {1094--1111},
  doi     = {10.1080/01621459.2017.1307116}
}
```