"""所有设置放在一个地方。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
STORE = Path(os.getenv("STORE_DIR", ROOT / "store"))            # 运行时的数据：预测记录、监控记录、MLflow
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{STORE / 'mlflow.db'}")

TIMEZONE = "Europe/Zurich"
ISSUE_HOUR = 8                      # 每天早上 8 点，预测明天 0 点到 23 点。这时只知道今天 8 点以前的数据
QUANTILES = (0.1, 0.5, 0.9)         # 预测一个范围：有 80% 的把握，实际用电在 P10 和 P90 之间
MODEL_NAME = "zurich-load-forecast"

# 监控：下面三个数来自 experiments.py，只用 2018 年的数据定的
BIAS_MEAN, BIAS_STD = -0.18, 2.14   # 平时每天的平均偏差和标准差（%）
CUSUM_LIMIT = 5.0                   # 累积超过 5 个标准差就报警

# 报警之后做什么
CORRECT_DAYS = 7                    # 应急修正：看最近 7 天，实际用电是预测的几倍
COOLDOWN_DAYS = 14                  # 刚重训过，两周内不再因为报警重训，等新数据积累
GATE = 1.05                         # 新模型上线前要考试：误差不能超过旧模型的 1.05 倍
