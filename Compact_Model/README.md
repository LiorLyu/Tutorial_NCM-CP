# Compact Model（Tutorial）

面向 **2 nm GAAFET** 的紧凑模型训练示例。

## 数据

数据集来自一次真实的 **DTCO flow**。本目录以 **N 型器件的 IV 特性** 作为示例（`n_iv.csv`），包含几何/工艺参数、偏置以及 `id` / `gm` / `gds` / `y` 等列。

另额外提供一份由 **HSPICE 批量仿真** 生成的大规模多工艺组合数据集，便于做数据效率 / 主动学习等实验：

| 文件 | 说明 |
|------|------|
| `n_iv.csv` | 基础示例集（约 9k 点），快速跑通训练流程 |
| `n_iv_multi_config.csv.xz` | HSPICE 批量仿真多配置大数据集（约 1.03M 点 / 128 组几何工艺组合；解压后与 `n_iv.csv` 同表头） |

解压大数据集：

```bash
xz -dk n_iv_multi_config.csv.xz   # 得到 n_iv_multi_config.csv（约 175 MB）
```

使用方式与基础集相同，例如：

```bash
python training.py --n_iv_csv n_iv_multi_config.csv --models_dir models
```

## 版本

当前为**早期基础版本**：目前的评测指标包括R2,MAPE,MAE等。


## 目标量 `y` 的含义

\[
y = \ln\frac{I_{\mathrm{d}}}{V_{\mathrm{ds}}}
\]

即漏电流与漏源电压之比的自然对数。训练时网络同时拟合 `y`、`gm`、`gds`；由 `y` 可按 \(I_{\mathrm{d}} = V_{\mathrm{ds}}\cdot e^{y}\) 还原电流，权重可自定义。

## 一些经验

1.训练辅助项增加二阶导，不过收益不高；
2.或可参考 胡正明（Chenming Hu） 组的文章；
3.（y,gms,gds）的target是一种行之有效且普遍采用的训练方法，但这不是必须的，最终目的是恢复出线性电流即可。依据IV电流的特性，有更好的训练方法吗？Btw, 需要注意Vds接近0处的IV电流特性，以及正负Vds对应Id应该翻转符号方向的原则；
4.网格搜索训练超参数的效益并不高，目前的epoch等超参容量已经足够；

## 改进方向
在现实设计中，我们注重efficiency，该早期版本是在全量数据集上训练的，有办法用更少的数据量就在全量的数据集上达到同样的准确率吗？（For fairness, test必须都在同样的完整dataset上评估，指标可以用R2,MAPE,MAE等指标）。比如，可以用主动学习来观察在哪些点上训练NCM最好，优化选点策略等;





## 快速使用

```bash
conda activate your_environment  # 按 requirements.txt 安装依赖
python training.py --n_iv_csv n_iv.csv --models_dir models
```

产物：`models/DC_model_n_type.pth`。
