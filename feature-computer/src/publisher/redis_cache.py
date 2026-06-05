"""Redis Hash-based feature cache for online inference.

Structure:
  Key:   feature:{market_id}:{outcome}:{timeframe}:{version}
  Hash:  feature_name → value (float as string)
  TTL:   2x market duration

The inference service reads features via HGETALL — one Redis call
per market/outcome/timeframe, no ClickHouse query needed at inference time.
"""

from typing import Optional

import redis as redis_lib

from ..utils.logger import get_logger
from ..utils.models import FeatureSet

logger = get_logger(__name__)


class RedisFeatureCache:
    def __init__(self, redis_client: redis_lib.Redis, prefix: str = "feature",
                 ttl_seconds: int = 7200):
        self.redis = redis_client
        self.prefix = prefix
        self.ttl = ttl_seconds

    def _cache_key(self, market_id: str, outcome: str, timeframe: str,
                   version: str = "v1") -> str:
        return f"{self.prefix}:{market_id}:{outcome}:{timeframe}:{version}"

    def put(self, feature_set: FeatureSet, version: str = "v1") -> None:
        """Store a full feature set in Redis Hash."""
        key = self._cache_key(
            feature_set.market_id, feature_set.outcome,
            feature_set.timeframe, version
        )
        mapping = {name: str(f.value) for name, f in feature_set.features.items()}
        mapping["_as_of"] = feature_set.as_of.isoformat()

        try:
            pipe = self.redis.pipeline()
            # Replace the hash atomically enough for our single-writer pattern so
            # removed/renamed feature fields do not linger in Redis forever.
            pipe.delete(key)
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, self.ttl)
            
            # Get current odds level to include in the event
            odds_feature = feature_set.features.get("odds_level")
            price = odds_feature.value if odds_feature else 0.5
            
            # Publish to the market:features stream to trigger prediction bridge instantly
            feature_event = {
                "market_id": feature_set.market_id,
                "outcome": feature_set.outcome,
                "timeframe": feature_set.timeframe,
                "timestamp": feature_set.as_of.isoformat(),
                "price": str(price),
            }
            pipe.xadd("market:features", feature_event, maxlen=10000)
            
            pipe.execute()
        except Exception as e:
            logger.error("Failed to write feature cache", key=key, error=str(e))

    def put_single(self, market_id: str, outcome: str, timeframe: str,
                   feature_name: str, value: float, version: str = "v1") -> None:
        key = self._cache_key(market_id, outcome, timeframe, version)
        try:
            pipe = self.redis.pipeline()
            pipe.hset(key, feature_name, str(value))
            pipe.expire(key, self.ttl)
            pipe.execute()
        except Exception as e:
            logger.error("Failed to write single feature to cache", key=key, error=str(e))

    def get_all(self, market_id: str, outcome: str, timeframe: str,
                version: str = "v1") -> Optional[dict[str, float]]:
        """Get all features for a market (used by inference service)."""
        key = self._cache_key(market_id, outcome, timeframe, version)
        try:
            data = self.redis.hgetall(key)
            if not data:
                return None
            result = {}
            for k, v in data.items():
                k_str = k.decode() if isinstance(k, bytes) else k
                if k_str.startswith("_"):
                    continue
                try:
                    result[k_str] = float(v.decode() if isinstance(v, bytes) else v)
                except (ValueError, TypeError):
                    continue
            return result
        except Exception as e:
            logger.error("Failed to read feature cache", key=key, error=str(e))
            return None

    def remove_stale(self, market_ids: set[str]) -> int:
        """Remove cache entries for markets no longer active."""
        removed = 0
        # SCAN for keys matching pattern and delete stale ones
        pattern = f"{self.prefix}:*"
        try:
            cursor = 0
            while True:
                cursor, keys = self.redis.scan(cursor, match=pattern, count=100)
                for key in keys:
                    key_str = key.decode() if isinstance(key, bytes) else key
                    # key format: feature:{market_id}:{outcome}:{timeframe}:{version}
                    parts = key_str.split(":")
                    if len(parts) >= 4:
                        mid = parts[1]
                        if mid not in market_ids:
                            self.redis.delete(key)
                            removed += 1
                if cursor == 0:
                    break
        except Exception as e:
            logger.error("Failed to clean stale cache entries", error=str(e))
        return removed
