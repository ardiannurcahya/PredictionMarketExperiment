import json
from unittest.mock import MagicMock, patch

import pandas as pd

from main import _load_training_frame, _save_metadata, cmd_train


FEATURES = [
    "odds_level", "odds_momentum_1", "odds_momentum_3", "odds_momentum_5",
    "odds_volatility_10", "odds_volatility_20", "odds_ema", "odds_ema_fast",
    "odds_ema_crossover", "odds_path_smoothness", "resolution_convergence",
    "effective_spread", "quoted_spread", "relative_spread", "order_flow_imbalance",
    "trade_intensity", "avg_trade_size", "trade_size_skew", "orderbook_imbalance",
    "quote_intensity", "price_impact_kyle", "btc_price", "btc_return_1m",
    "btc_return_5m", "btc_volatility_60m", "up_down_spread", "up_down_prob_sum",
]


def _training_df(rows: int = 4) -> pd.DataFrame:
    data = {name: [float(i) for i in range(rows)] for name in FEATURES}
    data["label"] = [i % 2 for i in range(rows)]
    return pd.DataFrame(data)


def test_load_training_frame_reads_expected_columns(tmp_path):
    input_file = tmp_path / "training_5m.parquet"
    _training_df(4).to_parquet(input_file)

    X, y = _load_training_frame(input_file)

    assert list(X.columns) == FEATURES
    assert list(y) == [0, 1, 0, 1]


def test_save_metadata_writes_json(tmp_path):
    path = _save_metadata(tmp_path, "5m", 123, {"train_auc": 0.8}, tmp_path / "input.parquet")
    payload = json.loads(path.read_text())

    assert payload["timeframe"] == "5m"
    assert payload["rows"] == 123
    assert payload["metrics"]["train_auc"] == 0.8


def test_cmd_train_saves_model_and_metadata(tmp_path):
    input_file = tmp_path / "training_5m.parquet"
    output_dir = tmp_path / "models"
    _training_df(6).to_parquet(input_file)

    args = MagicMock(
        timeframe="5m",
        input_file=str(input_file),
        dataset_dir=str(tmp_path),
        output_dir=str(output_dir),
        min_rows=2,
        validate=False,
        train_size=2,
        val_size=1,
        test_size=1,
        step_size=1,
    )

    trainer = MagicMock()
    trainer.train.return_value = {"train_auc": 0.75}

    with patch("main.XGBoostTrainer", return_value=trainer):
        rc = cmd_train(args)

    assert rc == 0
    trainer.save_model.assert_called_once()
    assert (output_dir / "btc_5m_v1.json").exists()


def test_cmd_train_rejects_too_few_rows(tmp_path):
    input_file = tmp_path / "training_5m.parquet"
    _training_df(3).to_parquet(input_file)

    args = MagicMock(
        timeframe="5m",
        input_file=str(input_file),
        dataset_dir=str(tmp_path),
        output_dir=str(tmp_path / "models"),
        min_rows=10,
        validate=False,
        train_size=2,
        val_size=1,
        test_size=1,
        step_size=1,
    )

    assert cmd_train(args) == 1
