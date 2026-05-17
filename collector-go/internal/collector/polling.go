package collector

import (
	"context"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/parser"
	"github.com/polymarket-trading/collector-go/internal/publisher"
)

type PollingManager struct {
	clobClient    *api.CLOBClient
	dataClient    *api.DataClient
	discovery     *MarketDiscovery
	publisher     *publisher.RedisPublisher
	config        *config.Config
	logger        *zap.Logger
	mu            sync.RWMutex
	activeTasks   map[string]context.CancelFunc
	polledTokens  map[string]bool
	polledMarkets map[string]bool
}

func NewPollingManager(
	clobClient *api.CLOBClient,
	dataClient *api.DataClient,
	discovery *MarketDiscovery,
	publisher *publisher.RedisPublisher,
	config *config.Config,
	logger *zap.Logger,
) *PollingManager {
	return &PollingManager{
		clobClient:    clobClient,
		dataClient:    dataClient,
		discovery:     discovery,
		publisher:     publisher,
		config:        config,
		logger:        logger,
		activeTasks:   make(map[string]context.CancelFunc),
		polledTokens:  make(map[string]bool),
		polledMarkets: make(map[string]bool),
	}
}

func (pm *PollingManager) StartPolling(ctx context.Context) {
	pm.logger.Info("Starting polling manager (continuous mode)...")

	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()

	for {
		pm.startPollersForNewMarkets(ctx)

		select {
		case <-ctx.Done():
			pm.logger.Info("Stopping polling manager")
			return
		case <-ticker.C:
		}
	}
}

func (pm *PollingManager) startPollersForNewMarkets(ctx context.Context) {
	markets := pm.discovery.GetAllMarkets()

	for _, market := range markets {
		tokenIDs, err := market.ParseTokenIDs()
		if err != nil {
			continue
		}

		pm.mu.Lock()

		for _, tokenID := range tokenIDs {
			key := market.ID + ":" + tokenID
			if !pm.polledTokens[key] {
				pm.polledTokens[key] = true
				go pm.pollOrderbook(ctx, market, tokenID)
			}
		}

		if !pm.polledMarkets[market.ID] {
			pm.polledMarkets[market.ID] = true
			go pm.pollTrades(ctx, market)
		}

		pm.mu.Unlock()
	}

	pm.logger.Debug("Polling refresh",
		zap.Int("markets", len(markets)),
		zap.Int("active_tokens", len(pm.polledTokens)),
		zap.Int("active_markets_trades", len(pm.polledMarkets)),
	)
}

func (pm *PollingManager) pollOrderbook(ctx context.Context, market *api.Market, tokenID string) {
	pm.logger.Info("Starting orderbook polling",
		zap.String("market", market.ID),
		zap.String("token", tokenID),
	)

	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()

	consecutiveErrors := 0

	for {
		select {
		case <-ctx.Done():
			pm.logger.Info("Stopping orderbook polling",
				zap.String("market", market.ID),
			)
			return
		case <-ticker.C:
			orderbook, err := pm.clobClient.GetOrderbook(ctx, tokenID)
			if err != nil {
				consecutiveErrors++
				if consecutiveErrors <= 3 {
					pm.logger.Error("Failed to fetch orderbook",
						zap.String("market", market.ID),
						zap.String("token", tokenID),
						zap.Int("attempt", consecutiveErrors),
						zap.Error(err),
					)
				} else if consecutiveErrors%30 == 0 {
					pm.logger.Debug("Orderbook still unavailable",
						zap.String("market", market.ID),
						zap.Int("consecutive_errors", consecutiveErrors),
					)
				}
				continue
			}
			consecutiveErrors = 0

			bestBid, bestAsk, bidSize, askSize := api.GetBestBidAsk(orderbook)

			outcomes, err := market.ParseOutcomes()
			if err != nil {
				continue
			}

			tokenIDs, err := market.ParseTokenIDs()
			if err != nil {
				continue
			}

			outcome := "UP"
			if len(outcomes) > 1 && len(tokenIDs) > 1 && tokenID == tokenIDs[1] {
				outcome = "DOWN"
			}

			event := parser.ParseOrderbook(market.ID, outcome, bestBid, bestAsk, bidSize, askSize)

			if err := pm.publisher.PublishOrderbook(ctx, event); err != nil {
				pm.logger.Error("Failed to publish orderbook",
					zap.String("market", market.ID),
					zap.Error(err),
				)
			}
		}
	}
}

func (pm *PollingManager) pollTrades(ctx context.Context, market *api.Market) {
	pm.logger.Info("Starting trade polling",
		zap.String("market", market.ID),
	)

	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	var lastTradeID string
	consecutiveErrors := 0

	for {
		select {
		case <-ctx.Done():
			pm.logger.Info("Stopping trade polling",
				zap.String("market", market.ID),
			)
			return
		case <-ticker.C:
			trades, err := pm.dataClient.GetTrades(ctx, market.ID, 100)
			if err != nil {
				consecutiveErrors++
				if consecutiveErrors <= 3 {
					pm.logger.Error("Failed to fetch trades",
						zap.String("market", market.ID),
						zap.Int("attempt", consecutiveErrors),
						zap.Error(err),
					)
				} else if consecutiveErrors%20 == 0 {
					pm.logger.Debug("Trades still unavailable",
						zap.String("market", market.ID),
						zap.Int("consecutive_errors", consecutiveErrors),
					)
				}
				continue
			}
			consecutiveErrors = 0

			newTrades := 0
			for _, trade := range trades {
				if trade.ID <= lastTradeID {
					continue
				}

				event := parser.ParseTrade(
					market.ID,
					trade.Outcome,
					trade.ID,
					api.ToFloat64(trade.Price),
					api.ToFloat64(trade.Size),
					trade.Side,
				)

				if err := pm.publisher.PublishTrade(ctx, event); err != nil {
					pm.logger.Error("Failed to publish trade",
						zap.String("market", market.ID),
						zap.Error(err),
					)
				}
				newTrades++
			}

			if len(trades) > 0 {
				lastTradeID = trades[len(trades)-1].ID
			}

			if newTrades > 0 {
				pm.logger.Info("Published new trades",
					zap.String("market", market.ID),
					zap.Int("count", newTrades),
				)
			}
		}
	}
}

func (pm *PollingManager) StopAll() {
	pm.mu.Lock()
	defer pm.mu.Unlock()

	for taskID, cancel := range pm.activeTasks {
		cancel()
		pm.logger.Info("Stopped task", zap.String("task_id", taskID))
	}

	pm.activeTasks = make(map[string]context.CancelFunc)
}
