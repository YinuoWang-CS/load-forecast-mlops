"""运行记录：每天预测了什么、误差多少、发生了什么事。用 SQLite，一个文件就够。"""
import sqlite3
import threading

import pandas as pd

from forecast.config import STORE, TIMEZONE

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (ts TEXT PRIMARY KEY, day TEXT, p10 REAL, p50 REAL, p90 REAL, raw REAL, version INTEGER);
CREATE TABLE IF NOT EXISTS daily (day TEXT PRIMARY KEY, mape REAL, raw_mape REAL, naive_mape REAL, bias REAL, covered REAL,
                                  cusum_high REAL, cusum_low REAL, alarm INTEGER, correcting INTEGER);
CREATE TABLE IF NOT EXISTS events (day TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path=None):
        self.path = path or STORE / "ops.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.local = threading.local()
        self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        """每个线程用自己的连接。接口会同时处理很多请求，共用一个连接会出错。"""
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        return self.local.db

    def save_forecast(self, day: str, forecast: pd.DataFrame, version: int) -> None:
        # INSERT OR REPLACE：同一天运行两次，结果也只有一份
        self.db.executemany("INSERT OR REPLACE INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?)",
                            [(t.tz_convert("UTC").isoformat(), day, *map(float, (r.p10, r.p50, r.p90, r.raw)), version) for t, r in forecast.iterrows()])

    def forecasts(self, first: str, last: str) -> pd.DataFrame:
        df = pd.read_sql("SELECT * FROM forecasts WHERE day BETWEEN ? AND ? ORDER BY ts", self.db, params=(first, last))
        df.index = pd.to_datetime(df.pop("ts"), utc=True).dt.tz_convert(TIMEZONE)
        return df

    def save_daily(self, day: str, **values) -> None:
        columns = ", ".join(["day", *values])
        self.db.execute(f"INSERT OR REPLACE INTO daily ({columns}) VALUES ({', '.join('?' * (len(values) + 1))})", (day, *values.values()))

    def daily(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM daily ORDER BY day", self.db, parse_dates=["day"], index_col="day")

    def event(self, day: str, kind: str, detail: str = "") -> None:
        self.db.execute("DELETE FROM events WHERE day = ? AND kind = ?", (day, kind))
        self.db.execute("INSERT INTO events VALUES (?, ?, ?)", (day, kind, detail))

    def events(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM events ORDER BY day", self.db)

    def get(self, key: str, default: str = "") -> str:
        row = self.db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (key, str(value)))
