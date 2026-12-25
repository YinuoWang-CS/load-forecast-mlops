"""用 MLflow 管理模型：每次训练用了什么数据、参数、成绩如何，现在线上用的是哪一版。

别名 champion 指向正在使用的版本。换模型就是把别名指到另一版，不用重新部署；出问题时，指回去就恢复了。

    python -m forecast.registry             列出所有版本
    python -m forecast.registry --use 3     改用第 3 版（回滚）
"""
import argparse
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd

# 不向 MLflow 官方发送使用统计，也关掉两种没有用的提示。要在导入之前设置
os.environ |= {"MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1", "GIT_PYTHON_REFRESH": "quiet"}
import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from forecast.config import MODEL_NAME, STORE, TRACKING_URI


def client() -> MlflowClient:
    STORE.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if not mlflow.get_experiment_by_name(MODEL_NAME):
        # 模型文件放在 store/artifacts。用云端时，把它换成 S3 之类的地址
        mlflow.create_experiment(MODEL_NAME, artifact_location=(STORE / "artifacts").resolve().as_uri())
    mlflow.set_experiment(MODEL_NAME)
    return MlflowClient()


def save(model, metrics: dict, tags: dict) -> int:
    """登记一个新版本，返回版本号。这时还没有上线。"""
    c = client()
    with mlflow.start_run(tags=tags) as run, tempfile.TemporaryDirectory() as folder:
        mlflow.log_params(getattr(model, "params", {}))
        mlflow.log_metrics(metrics)
        path = Path(folder) / "model.joblib"
        joblib.dump(model, path, compress=3)
        mlflow.log_artifact(str(path), "model")
        try:
            c.create_registered_model(MODEL_NAME)
        except MlflowException:
            pass                                                          # 已经有了
        version = c.create_model_version(MODEL_NAME, f"{run.info.artifact_uri}/model", run.info.run_id, tags=tags)
    return int(version.version)


def promote(version: int) -> None:
    client().set_registered_model_alias(MODEL_NAME, "champion", str(version))


def champion() -> tuple[int, object]:
    """正在使用的版本号和模型。"""
    c = client()
    found = c.get_model_version_by_alias(MODEL_NAME, "champion")
    folder = mlflow.artifacts.download_artifacts(run_id=found.run_id, artifact_path="model")
    return int(found.version), joblib.load(Path(folder) / "model.joblib")


def champion_version() -> int | None:
    """只问版本号，不下载模型。接口用它检查有没有换模型。"""
    try:
        return int(client().get_model_version_by_alias(MODEL_NAME, "champion").version)
    except MlflowException:
        return None


def versions() -> pd.DataFrame:
    """所有版本，新的在前面。"""
    c, now = client(), champion_version()
    rows = []
    for v in c.search_model_versions(f"name='{MODEL_NAME}'"):
        metrics = c.get_run(v.run_id).data.metrics
        rows.append({"版本": int(v.version), "日期": v.tags.get("day"), "原因": v.tags.get("reason"), "考试误差（%）": metrics.get("exam_mape"),
                     "旧模型误差（%）": metrics.get("champion_mape"), "通过": v.tags.get("passed") == "True", "正在使用": int(v.version) == now})
    return pd.DataFrame(rows).sort_values("版本", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--use", type=int, metavar="版本号")
    args = p.parse_args()
    if args.use:
        promote(args.use)
    print(versions().round(2).to_string(index=False))


if __name__ == "__main__":
    main()
