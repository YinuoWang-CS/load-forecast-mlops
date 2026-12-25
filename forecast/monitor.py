"""监控：怎么知道模型不准了？

两类方法：
- 看输入（PSI、KS）：数据的分布和训练时不一样了吗？不需要等真实结果，但季节变化也会让它报警
- 看误差（CUSUM）：预测是不是一直偏高或一直偏低？需要等真实结果，但更直接

哪个更好用？experiments.py 用真实数据比较过，最后选了 CUSUM。
"""
from dataclasses import dataclass

import numpy as np


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI：两组数据的分布差多少。常见的说法是：小于 0.1 没有变化，大于 0.25 变化很大。

    把参考数据分成 10 份，每份 10%。看现在的数据在每一份里占多少，差得越多，PSI 越大。
    """
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(reference, edges)[0] / len(reference) + 1e-4                # 加一个很小的数，避免除以 0
    b = np.histogram(current, edges)[0] / len(current) + 1e-4
    return float(((b - a) * np.log(b / a)).sum())


@dataclass
class Cusum:
    """累积和：把每天的偏差加起来。偶尔偏高、偶尔偏低会互相抵消，一直往一个方向偏就会越加越大。

    slack：允许的正常波动。每天先扣掉这么多，所以小的波动不会累积。
    limit：累积超过多少就报警。
    两个数的单位都是「平时误差的标准差」。
    """
    mean: float
    std: float
    slack: float = 1.0
    limit: float = 4.0
    high: float = 0.0           # 实际比预测高，累积了多少
    low: float = 0.0            # 实际比预测低，累积了多少

    def update(self, bias: float) -> bool:
        """放进一天的平均偏差（%），返回要不要报警。"""
        if max(self.high, self.low) > self.limit:             # 上一次已经报过警，从 0 重新开始
            self.high = self.low = 0.0
        z = (bias - self.mean) / self.std
        self.high = max(0.0, self.high + z - self.slack)
        self.low = max(0.0, self.low - z - self.slack)
        return max(self.high, self.low) > self.limit
