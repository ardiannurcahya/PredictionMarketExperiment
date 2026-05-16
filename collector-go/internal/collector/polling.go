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
	clobClient  *api.CLOBClient
	dataClient  *api.DataClient
	discovery   *MarketDiscovery
	publisher   *publisher.RedisPublisher
	config      *config.Config
	logger      *zap.Logger
	mu          sync.RWMutex
	activeTasks map[string]context.CancelFunc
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
		clobClient:  clobClient,
		dataClient:  dataClient,
		discovery:   discovery,
		publisher:   publisher,
		config:      config,
		logger:      logger,
		activeTasks: make(map[string]context.CancelFunc),
	}
}

func (pm *PollingManager) StartPolling(ctx context.Context) {
	pm.logger.Info("Starting polling manager...")

	markets := pm.discovery.GetAllMarkets()
	var wg sync.WaitGroup

	for _, market := range markets {
		tokenIDs, err := market.ParseTokenIDs()
		if err != nil {
			pm.logger.Error("Failed to parse token IDs",
				zap.String("market", market.ID),
				zap.Error(err),
			)
			continue
		}

		for _, tokenID := range tokenIDs {
			wg.Add(2)
			go func(m *api.Market, tid string) {
				defer wg.Done()
				pm.pollOrderbook(ctx, m, tid)
			}(market, tokenID)

			go func(m *api.Market) {
				defer wg.Done()
				pm.pollTrades(ctx, m)
			}(market)
		}
	}

	pm.logger.Info("All polling tasks started",
		zap.Int("markets", len(markets)),
	)

	wg.Wait()
}

func (pm *PollingManager) pollOrderbook(ctx context.Context, market *api.Market, tokenID string) {
	pm.logger.Info("Starting orderbook polling",
		zap.String("market", market.ID),
		zap.String("token", tokenID),
	)

	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()

	consecutiveErrors := 0
	const maxConsecutiveErrors = 3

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
				if consecutiveErrors <= maxConsecutiveErrors {
					pm.logger.Error("Failed to fetch orderbook",
						zap.String("market", market.ID),
						zap.String("token", tokenID),
						zap.Error(err),
					)
				}
				if consecutiveErrors >= maxConsecutiveErrors {
					pm.logger.Info("Stopping orderbook polling after consecutive failures",
						zap.String("market", market.ID),
						zap.String("token", tokenID),
						zap.Int("errors", consecutiveErrors),
					)
					return
				}
				continue
			}
			consecutiveErrors = 0

			bestBid, bestAsk, bidSize, askSize := api.GetBestBidAsk(orderbook)

			outcomes, err := market.ParseOutcomes()
			if err != nil {
				pm.logger.Error("Failed to parse outcomes",
					zap.String("market", market.ID),
					zap.Error(err),
				)
				continue
			}

			tokenIDs, err := market.ParseTokenIDs()
			if err != nil {
				pm.logger.Error("Failed to parse token IDs",
					zap.String("market", market.ID),
					zap.Error(err),
				)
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

			pm.logger.Debug("Published orderbook",
				zap.String("market", market.ID),
				zap.String("outcome", outcome),
				zap.Float64("midpoint", event.Midpoint),
				zap.Float64("spread", event.Spread),
			)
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
	const maxConsecutiveErrors = 3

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
				if consecutiveErrors <= maxConsecutiveErrors {
					pm.logger.Error("Failed to fetch trades",
						zap.String("market", market.ID),
						zap.Error(err),
					)
				}
				if consecutiveErrors >= maxConsecutiveErrors {
					pm.logger.Info("Stopping trade polling after consecutive failures",
						zap.String("market", market.ID),
						zap.Int("errors", consecutiveErrors),
					)
					return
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
