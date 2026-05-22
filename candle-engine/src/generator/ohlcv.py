"""OHLCV candle generator from trade and orderbook data."""

from collections import defaultdict
from datetime import datetime
from typing import Optional

from ..utils.config import CandleConfig
from ..utils.helpers import floor_timestamp, is_candle_complete
from ..utils.logger import get_logger
from ..utils.models import Candle, OrderbookEvent, Timeframe, TradeEvent

logger = get_logger(__name__)


class OHLCVGenerator:
    """Generate OHLCV candles from trade and orderbook events."""

    def __init__(self, config: CandleConfig) -> None:
        self.config = config
        # Active candles: {(market_id, outcome, timeframe): Candle}
        self.active_candles: dict[tuple[str, str, str], Candle] = {}
        # Completed candles ready for storage
        self.completed_candles: list[Candle] = []

    def process_trade(self, trade: TradeEvent) -> list[Candle]:
        """Process a trade event and return any completed candles."""
        completed = []

        for tf_name, tf_config in self.config.timeframes.items():
            key = (trade.market_id, trade.outcome, tf_name)
            interval_seconds = tf_config.interval_seconds

            # Get or create candle
            candle = self._get_or_create_candle(
                trade.market_id,
                trade.outcome,
                tf_name,
                interval_seconds,
                trade.timestamp,
                trade.price,
            )

            # Check if we need to rotate candle
            candle_start = floor_timestamp(trade.timestamp, interval_seconds)
            if candle.timestamp < candle_start:
                # Current candle is from previous period, complete it
                candle.is_complete = True
                completed.append(candle)

                # Create new candle
                candle = self._create_candle(
                    trade.market_id,
                    trade.outcome,
                    tf_name,
                    candle_start,
                    trade.price,
                )
                self.active_candles[key] = candle

            # Update candle with trade
            candle.update_with_trade(trade)

        return completed

    def process_orderbook(self, orderbook: OrderbookEvent) -> list[Candle]:
        """Process an orderbook event and return any completed candles."""
        completed = []

        for tf_name, tf_config in self.config.timeframes.items():
            key = (orderbook.market_id, orderbook.outcome, tf_name)
            interval_seconds = tf_config.interval_seconds

            # Get or create candle if not exists (use midpoint as price)
            candle = self._get_or_create_candle(
                orderbook.market_id,
                orderbook.outcome,
                tf_name,
                interval_seconds,
                orderbook.timestamp,
                orderbook.midpoint,
            )

            # Check if we need to rotate candle
            candle_start = floor_timestamp(orderbook.timestamp, interval_seconds)
            if candle.timestamp < candle_start:
                candle.is_complete = True
                completed.append(candle)

                candle = self._create_candle(
                    orderbook.market_id,
                    orderbook.outcome,
                    tf_name,
                    candle_start,
                    orderbook.midpoint,
                )
                self.active_candles[key] = candle

            candle.update_with_orderbook(orderbook)

        return completed

    def check_stale_candles(self, current_time: Optional[datetime] = None) -> list[Candle]:
        """Check for and complete stale candles."""
        if current_time is None:
            current_time = datetime.utcnow()

        completed = []
        stale_keys = []

        for key, candle in self.active_candles.items():
            _, _, tf_name = key
            interval_seconds = self.config.timeframes[tf_name].interval_seconds

            if is_candle_complete(candle.timestamp, interval_seconds, current_time):
                candle.is_complete = True
                completed.append(candle)
                stale_keys.append(key)

        for key in stale_keys:
            del self.active_candles[key]

        return completed

    def _get_or_create_candle(
        self,
        market_id: str,
        outcome: str,
        timeframe: str,
        interval_seconds: int,
        trade_time: datetime,
        initial_price: float,
    ) -> Candle:
        """Get existing candle or create new one."""
        key = (market_id, outcome, timeframe)

        if key in self.active_candles:
            return self.active_candles[key]

        candle_start = floor_timestamp(trade_time, interval_seconds)
        candle = self._create_candle(market_id, outcome, timeframe, candle_start, initial_price)
        self.active_candles[key] = candle
        return candle

    def _create_candle(
        self,
        market_id: str,
        outcome: str,
        timeframe: str,
        timestamp: datetime,
        initial_price: float,
    ) -> Candle:
        """Create a new candle."""
        return Candle(
            timestamp=timestamp,
            market_id=market_id,
            outcome=outcome,
            timeframe=timeframe,
            open_odds=initial_price,
            high_odds=initial_price,
            low_odds=initial_price,
            close_odds=initial_price,
            volume_shares=0.0,
            midpoint=initial_price,
        )

    def get_active_candle_count(self) -> int:
        """Get count of active candles."""
        return len(self.active_candles)

    def get_completed_candles(self) -> list[Candle]:
        """Get and clear completed candles."""
        candles = self.completed_candles.copy()
        self.completed_candles.clear()
        return candles

    def get_market_candles(self, market_id: str, outcome: str) -> list[Candle]:
        """Return active candles for one market/outcome across timeframes."""
        return [
            candle
            for (mid, out, _tf), candle in self.active_candles.items()
            if mid == market_id and out == outcome
        ]

    def flush_all(self) -> list[Candle]:
        """Flush all active candles (for shutdown)."""
        candles = []
        for candle in self.active_candles.values():
            candle.is_complete = True
            candles.append(candle)
        self.active_candles.clear()
        return candles
