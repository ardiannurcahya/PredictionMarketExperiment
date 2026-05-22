import json
from unittest.mock import MagicMock, patch

import pandas as pd

from main import (
    _derive_split_sizes,
    _load_training_frame,
    _save_metadata,
    cmd_status,
    cmd_train,
    cmd_validate,
)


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


def test_derive_split_sizes_returns_valid_sizes():
    train_size, val_size, test_size, step_size = _derive_split_sizes(28)

    assert train_size > 0
    assert val_size > 0
    assert test_size > 0
    assert train_size + val_size + test_size == 28
    assert step_size == test_size


def test_cmd_status_reads_manifest_and_dataset(tmp_path, capsys):
    dataset_dir = tmp_path / "datasets"
    training_dir = dataset_dir / "5m" / "training"
    full_dir = dataset_dir / "5m" / "full"
    training_dir.mkdir(parents=True)
    full_dir.mkdir(parents=True)
    _training_df(8).to_parquet(training_dir / "training_5m.parquet")
    (full_dir / "manifest.json").write_text(json.dumps({"markets": 4, "date_min": "2024-01-01", "date_max": "2024-01-02"}))

    args = MagicMock(dataset_dir=str(dataset_dir), timeframes=["5m"])
    rc = cmd_status(args)
    out = capsys.readouterr().out

    assert rc == 0
    assert "[5m]" in out
    assert "rows: 8" in out
    assert "markets: 4" in out


def test_cmd_validate_uses_adaptive_splits(tmp_path, capsys):
    input_file = tmp_path / "training_15m.parquet"
    _training_df(28).to_parquet(input_file)
    args = MagicMock(
        timeframe="15m",
        dataset_dir=str(tmp_path),
        input_file=str(input_file),
        auto_validate=True,
        train_size=50,
        val_size=10,
        test_size=10,
        step_size=10,
    )

    with patch("main.WalkForwardValidator") as mock_validator_cls:
        validator = MagicMock()
        validator.results = [{"fold": 1}]
        validator.validate.return_value = {"mean_auc": 0.7}
        mock_validator_cls.return_value = validator

        rc = cmd_validate(args)

    out = capsys.readouterr().out
    assert rc == 0
    assert '"timeframe": "15m"' in out
    mock_validator_cls.assert_called_once()
