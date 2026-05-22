import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from main import cmd_status


def test_status_reports_dataset_and_model(tmp_path, capsys):
    dataset_dir = tmp_path / "datasets"
    models_dir = tmp_path / "models"
    full_dir = dataset_dir / "5m" / "full"
    full_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    pd.DataFrame({"market_id": ["m1"], "label": [1]}).to_parquet(full_dir / "dataset_5m.parquet")
    (models_dir / "btc_5m_v1.joblib").write_text("stub", encoding="utf-8")

    args = MagicMock(dataset_dir=str(dataset_dir), models_dir=str(models_dir), timeframes=["5m"])
    rc = cmd_status(args)
    out = capsys.readouterr().out

    assert rc == 0
    assert "dataset: present" in out
    assert "model:   present" in out
