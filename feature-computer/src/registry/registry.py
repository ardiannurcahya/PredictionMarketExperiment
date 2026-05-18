"""Feature Registry — loads feature definitions from YAML and exposes lookup API.

Drives both streaming and batch computation. Every feature must be registered here.
"""

from pathlib import Path
from typing import Optional

import yaml

from ..utils.models import FeatureDefinition


class FeatureRegistry:
    def __init__(self, registry_path: Optional[str] = None):
        if registry_path is None:
            registry_path = str(
                Path(__file__).parent.parent.parent / "feature_registry.yaml"
            )

        with open(registry_path) as f:
            raw = yaml.safe_load(f)

        self._registry_version = raw.get("version", 1)
        self._definitions: dict[str, FeatureDefinition] = {}
        self._by_group: dict[str, list[FeatureDefinition]] = {}
        self._computation_order: list[str] = []
        self._snapshot_features: list[str] = []
        self._stateful_features: list[str] = []
        self._derived_features: list[str] = []

        self._load(raw.get("feature_groups", {}))

    def _load(self, groups: dict) -> None:
        for group_name, group_data in groups.items():
            self._by_group[group_name] = []
            for feat_data in group_data.get("features", []):
                name = feat_data["name"]

                feat = FeatureDefinition(
                    name=name,
                    version=feat_data.get("version", "v1"),
                    group=group_name,
                    description=feat_data.get("description", ""),
                    inputs=feat_data.get("inputs", []),
                    computation=feat_data.get("computation", ""),
                    params=feat_data.get("params", {}),
                    output_type=feat_data.get("output_type", "float64"),
                    valid_range=feat_data.get("valid_range", []),
                    depends_on=feat_data.get("depends_on", []),
                )

                self._definitions[name] = feat
                self._by_group[group_name].append(feat)

                # Classify by computation type for execution ordering
                comp = feat.computation
                if comp == "derived":
                    self._derived_features.append(name)
                elif comp in ("snapshot", "spread", "imbalance", "effective_spread"):
                    self._snapshot_features.append(name)
                else:
                    self._stateful_features.append(name)

        # Build computation order: snapshots first, then stateful, then derived
        self._computation_order = (
            self._snapshot_features + self._stateful_features + self._derived_features
        )

    @property
    def version(self) -> int:
        return self._registry_version

    @property
    def computation_order(self) -> list[str]:
        """Order in which features should be computed to satisfy dependencies."""
        return self._computation_order

    @property
    def feature_names(self) -> list[str]:
        return list(self._definitions.keys())

    @property
    def snapshot_features(self) -> list[str]:
        return self._snapshot_features[:]

    @property
    def stateful_features(self) -> list[str]:
        return self._stateful_features[:]

    def get(self, name: str) -> FeatureDefinition:
        if name not in self._definitions:
            raise KeyError(f"Feature '{name}' not found in registry")
        return self._definitions[name]

    def get_group(self, group_name: str) -> list[FeatureDefinition]:
        return self._by_group.get(group_name, [])

    def get_inputs_for_feature(self, name: str) -> list[str]:
        feat = self.get(name)
        inputs = list(feat.inputs)
        for dep in feat.depends_on:
            dep_feat = self.get(dep)
            inputs.extend(dep_feat.inputs)
        return list(set(inputs))

    def validate_value(self, name: str, value: float) -> bool:
        feat = self.get(name)
        if not feat.valid_range:
            return True
        lo, hi = feat.valid_range[0], feat.valid_range[1]
        if lo is not None and value < lo:
            return False
        if hi is not None and value > hi:
            return False
        return True

    def list_by_type(self, computation_type: str) -> list[FeatureDefinition]:
        return [f for f in self._definitions.values() if f.computation == computation_type]

    def __len__(self) -> int:
        return len(self._definitions)

    def __iter__(self):
        return iter(self._definitions.values())

    def __contains__(self, name: str) -> bool:
        return name in self._definitions
