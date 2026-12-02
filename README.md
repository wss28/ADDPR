# ADDPR

ADDPR 替换 [HYDRA](https://github.com/thedatumorg/HYDRA/blob/main/TSB-AD/TSB_AD/models/HYDRA.py) 的层次近邻压缩。HYDRA 在每一层把窗口连向最近邻，并留下被更多窗口指向的那个端点。入度大的正常枢纽会吞掉远处的窗口，重复出现的异常也会因为自成一团而被当成中心。ADDPR 只合并秩上彼此接近的窗口，每个连通块由质量最大的成员代表，检索时只拿更重的中心做参照。轻簇到重中心的距离就是这一层的异常证据。

## 检测流程

1. 沿用 HYDRA 的滑窗。多元序列按通道做 z-score，一元序列保持原幅度。
2. 做多次随机化层次划分。第一次划分使用完整参考集；其余划分做时间块子采样和随机特征子空间。每一层用最近邻距离的保守上尾秩决定能不能合并：秩小表示这条边太远，窗口留在自己的簇里。并列时用该划分的随机偏好打破。连通块的代表是质量最大的窗口，质量再比最近邻距离。
3. 一个窗口的参照中心是质量严格更大的那些代表。已经处在最重的簇里时，参照就是自己的代表，距离接近零。重复异常和单点离群因此不会因为靠近自己的副本而变成中心，也不会被枢纽直接吞掉。下一层只保留这些代表，再按同样的规则压缩。
4. 到参照中心的距离再换成保守上尾秩 `#{j : d_j >= d_i} / n`。并列距离得到同一个秩。层级权重由四项可靠性的几何平均决定：跨分区秩相关、异常尾集合的 Jaccard、最重中心集合的 Jaccard，以及相邻层归一化隔离份额之差在分区间的稳定性。跨分区方差按可靠性向各层中位方差收缩，权重再截断到上限（默认单层不超过 0.5）。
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
