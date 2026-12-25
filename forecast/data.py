"""下载和清洗数据。

    python -m forecast.data          生成 data/hourly.parquet

数据：苏黎世全市每 15 分钟的用电量，和市内气象站的天气（Open Data Zürich，由 darts 项目整理）。
"""
import hashlib
import urllib.request

import numpy as np
import pandas as pd

from forecast.config import DATA, TIMEZONE

URL = "https://raw.githubusercontent.com/unit8co/darts/master/datasets/zurich_electricity_consumption.csv"
SHA256 = "994d0b97cc062850231f9a8947e2a64cef10759422f47f4a318e55ec181f0b2c"
HOURLY = DATA / "hourly.parquet"


def download() -> pd.DataFrame:
    path = DATA / "raw" / "zurich.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:       # 文件变了就停下来，不要用不一样的数据算出不一样的结果
        raise ValueError("下载的文件和原来的不一样，请检查")
    return pd.read_csv(path, parse_dates=["Timestamp"], index_col="Timestamp")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """15 分钟一条 → 每小时一条，单位换成兆瓦（MW），时间换成瑞士时间。"""
    # 文件里没有写时区。早高峰在冬天和夏天差 1 小时，说明它不跟着夏令时走；对照上班时间，应该是 UTC。darts 的说明也这样写
    df = raw.tz_localize("UTC")
    hourly = pd.DataFrame({
        # NE5 是中压（工厂、大公司），NE7 是低压（家庭、小商店），加起来是全市
        # 原始单位是「每 15 分钟多少千瓦时」。× 4 变成每小时，÷ 1000 变成兆瓦
        "load": (df["Value_NE5"] + df["Value_NE7"]) * 4 / 1000,
        "temp": df["T [°C]"], "sun": df["StrGlo [W/m2]"],
    }).resample("1h").mean().iloc[:-1]                                # 最后一个小时只有一条记录，不完整，去掉
    return hourly.tz_convert(TIMEZONE)


def find_bad(df: pd.DataFrame) -> pd.Series:
    """找出明显错误的数据：比前后几周同一时间的中位数低一半，或者高一半。

    中位数不怕个别错误值：4 个数里有 1 个错了，中位数也不会变很多。
    但只剩 2 个数时（最开头和最后一周），1 个错误值就能把中位数带偏，所以少于 3 个数就不判断。
    """
    nearby = pd.concat([df["load"].shift(24 * 7 * k) for k in (-2, -1, 1, 2)], axis=1)
    around = nearby.median(axis=1).where(nearby.count(axis=1) >= 3)
    ratio = df["load"] / around
    return (ratio < 0.5) | (ratio > 1.5)


def load() -> pd.DataFrame:
    """给其他程序用的数据。错误的用电量变成空值，由模型自己处理，不猜一个数填进去。"""
    df = pd.read_parquet(HOURLY)
    df.index = df.index.tz_convert(TIMEZONE)
    df.loc[df["bad"], "load"] = np.nan
    return df


def main() -> None:
    df = clean(download())
    df["bad"] = find_bad(df)
    df.astype({c: "float32" for c in df.columns if c != "bad"}).to_parquet(HOURLY, compression="zstd")
    days = sorted({str(t.date()) for t in df.index[df["bad"]]})
    print(f"{len(df):,} 小时，{df.index[0]} 到 {df.index[-1]}，平均 {df['load'].mean():.0f} MW")
    print(f"错误数据：{int(df['bad'].sum())} 小时，在 {days}。文件大小 {HOURLY.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
