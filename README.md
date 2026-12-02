# ADDPR

ADDPR 在 [HYDRA](https://github.com/thedatumorg/HYDRA/blob/main/TSB-AD/TSB_AD/models/HYDRA.py) 的层次近邻压缩上替换原来的逐层 z-score 再取最大。HYDRA 把滑动窗口按最近邻关系逐层收成代表窗口，再用各层到代表集的距离做异常分数。z-score 最大池化会受距离的非线性单调变换影响，也会让单一尺度决定最终分数。ADDPR 仍用同一套压缩，只改证据如何跨层、跨分区合并。

## 检测流程

1. 沿用 HYDRA 的滑窗。多元序列按通道做 z-score，一元序列保持原幅度。
2. 做多次随机化层次划分。第一次划分使用完整参考集；其余划分做时间块子采样、随机特征子空间，并在并列流行度上随机打破平局。每一层只保留一次代表集，不再把最细一层的 1-NN 距离重复计入。
3. 每个窗口到该层代表集的距离换成保守上尾秩 `#{j : d_j >= d_i} / n`。并列距离得到同一个秩，严格递增的距离变换不改变秩。
4. 层级权重由四项可靠性的几何平均决定：跨分区秩相关、异常尾集合的 Jaccard、近邻 hub 集合的 Jaccard，以及相邻层归一化隔离份额之差在分区间的稳定性。跨分区方差按可靠性向各层中位方差收缩，权重再截断到上限（默认单层不超过 0.5）。
5. 稳健分支是丢掉每个窗口最强一层后的加权均值，用来保留跨尺度持续偏高的异常。敏感分支是各层证据的最大值，用来保留只在单个尺度上出现的异常。两条分支各自再变成上尾秩，取更极端的一条。
6. 窗口分数重叠平均回时间轴后，按时间块的块内最大值做经验上尾秩。输出的 `tail_probability` 是块级尾概率，并被写回块内每个时间点。

整个过程没有梯度训练，也不使用异常标签。

## 这个尾概率在什么前提下可读成误报

块统计量可交换时，块尾概率是保守的块级误报概率：在同一个阈值下，一个可交换的正常块被判得至少这么极端的概率不超过该阈值。它不是逐点 p 值，块内定位要看 `point_score`。序列存在趋势、季节性或长程依赖时，块并不交换，这个读法不再成立。层级权重是稳定性启发式，不是某一风险函数下的最优权重。

## 用法

```python
import numpy as np
from addpr import ADDPR

series = np.sin(np.linspace(0, 20, 500))
series[220:240] += 5
result = ADDPR(win_size=30, n_partitions=4, random_state=0).score_series(series)
# result.tail_probability 越小越异常；result.point_score 用于块内定位
```

`HYDRA` 类仍保留原来的压缩、逐层距离和 z-score 最大池化，便于对照。默认近邻后端会优先用 hnswlib 或 pynndescent，没有安装时使用 sklearn 的精确近邻。参考集默认最多 2500 个窗口。

## 引用

层次压缩来自 HYDRA: A Multi-Level Hierarchy-Driven Approach for Robust Anomaly Detection in Time Series, Proceedings of the ACM on Management of Data, 2026. https://doi.org/10.1145/3802074
