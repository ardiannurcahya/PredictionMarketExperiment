"""Tests for model.py — model loading and management."""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import yaml


class TestModelManagerLoadConfig:
    def test_loads_config_from_path(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"ml": {"model_path": "/test/models", "models": {
                "btc_5m": "m.joblib"}}}, f)
            config_path = f.name

        try:
            with patch("src.model.joblib"):
                from src.model import ModelManager
                mgr = ModelManager(config_path)
                assert mgr.model_path == "/test/models"
        finally:
            Path(config_path).unlink()

    def test_returns_empty_dict_when_config_missing(self):
        from src.model import ModelManager
        mgr = ModelManager(config_path="/nonexistent/config.yaml")
        assert mgr.config == {}

    def test_uses_env_var_for_config_path(self, monkeypatch):
        monkeypatch.setenv("CONFIG_PATH", "/custom/path.yaml")
        from src.model import ModelManager
        with patch("src.model.ModelManager._load_config") as mock_load:
            mock_load.return_value = {"ml": {"model_path": "./m"}}
            mgr = ModelManager()
            mock_load.assert_called_with("/custom/path.yaml")


class TestModelLoading:
    def test_skips_missing_model_files(self, tmp_path):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({
            "ml": {
                "model_path": str(model_dir),
                "models": {"btc_5m": "btc_5m_v1.joblib"}
            }
        }))

        from src.model import ModelManager
        mgr = ModelManager(config_path=str(config_path))
        loaded = mgr.load_all_models()
        assert loaded == 0
        assert not mgr.models_loaded()

    def test_loads_valid_model(self, tmp_path):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        # Create the file so Path.exists() passes
        (model_dir / "test_model.joblib").touch()
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({
            "ml": {
                "model_path": str(model_dir),
                "models": {"5m": "test_model.joblib"}
            }
        }))

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.5, 0.5]])

        with patch("src.model.joblib") as mock_joblib:
            mock_joblib.load.return_value = mock_model
            from src.model import ModelManager
            mgr = ModelManager(config_path=str(config_path))
            loaded = mgr.load_all_models()
            assert loaded == 1
            assert mgr.models_loaded()
            assert mgr.list_models() == ["5m"]

    def test_rejects_model_without_predict_proba(self, tmp_path):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "bad_model.joblib").touch()
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({
            "ml": {
                "model_path": str(model_dir),
                "models": {"5m": "bad_model.joblib"}
            }
        }))

        bad_model = {"not": "a model"}
        with patch("src.model.joblib") as mock_joblib:
            mock_joblib.load.return_value = bad_model
            from src.model import ModelManager
            mgr = ModelManager(config_path=str(config_path))
            loaded = mgr.load_all_models()
            assert loaded == 0


class TestModelManagerGetters:
    def test_get_model_returns_none_for_unknown_timeframe(self):
        with patch("src.model.ModelManager._load_config") as mock_load:
            mock_load.return_value = {"ml": {"model_path": "./m"}}
            from src.model import ModelManager
            mgr = ModelManager()
            assert mgr.get_model("unknown") is None

    def test_models_loaded_false_initially(self):
        with patch("src.model.ModelManager._load_config") as mock_load:
            mock_load.return_value = {"ml": {"model_path": "./m"}}
            from src.model import ModelManager
            mgr = ModelManager()
            assert not mgr.models_loaded()
            assert mgr.list_models() == []
