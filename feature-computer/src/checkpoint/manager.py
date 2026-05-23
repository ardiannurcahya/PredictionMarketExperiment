"""Checkpoint manager for feature computer state.

Every N seconds, serializes in-memory state to Redis so the computer can
resume with <30s of data loss after a crash.

Uses a dedicated Redis stream for checkpoint events (ordered, replayable).
Also stores latest snapshot as a plain Redis key for fast restart.
"""

import json
import time
from datetime import datetime
from typing import Optional

import redis as redis_lib

from ..utils.logger import get_logger
from ..utils.metrics import checkpoint_last_timestamp

logger = get_logger(__name__)


class CheckpointManager:
    SNAPSHOT_TTL_SECONDS = 3600

    def __init__(self, redis_client: redis_lib.Redis, stream_name: str = "market:feature_checkpoint"):
        self.redis = redis_client
        self.stream = stream_name
        self._snapshot_key = "feature:checkpoint:latest"
        self._last_checkpoint: Optional[datetime] = None

    def save(self, states: list[dict]) -> bool:
        """Save checkpoint of all active states."""
        if not states:
            return True

        now = datetime.utcnow()
        checkpoint_data = {
            "timestamp": now.isoformat(),
            "state_count": len(states),
            "states": states,
        }

        payload = json.dumps(checkpoint_data, default=str)

        try:
            # Publish to checkpoint stream
            self.redis.xadd(self.stream, {"data": payload}, maxlen=100)

            # Also store as plain key for fast restart
            self.redis.setex(self._snapshot_key, self.SNAPSHOT_TTL_SECONDS, payload)

            self._last_checkpoint = now
            checkpoint_last_timestamp.set(now.timestamp())

            return True
        except Exception as e:
            logger.error("Failed to save checkpoint", error=str(e))
            return False

    def load_latest(self) -> Optional[list[dict]]:
        """Load the most recent checkpoint for state restoration."""
        try:
            data = self.redis.get(self._snapshot_key)
            if not data:
                return None

            payload = json.loads(data.decode() if isinstance(data, bytes) else data)
            return payload.get("states", [])
        except Exception as e:
            logger.error("Failed to load checkpoint", error=str(e))
            return None

    def get_lag_seconds(self) -> float:
        if self._last_checkpoint is None:
            return float("inf")
        return (datetime.utcnow() - self._last_checkpoint).total_seconds()

    @property
    def last_checkpoint_time(self) -> Optional[datetime]:
        return self._last_checkpoint
