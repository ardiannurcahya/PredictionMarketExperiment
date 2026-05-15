package collector

import (
	"context"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/config"
)

type MarketDiscovery struct {
	gammaClient *api.GammaClient
	config      *config.Config
	logger      *zap.Logger
	mu          sync.RWMutex
	markets     map[string]*api.Market
	tokenMap    map[string]string // token_id -> market_id
}

func NewMarketDiscovery(gammaClient *api.GammaClient, config *config.Config, logger *zap.Logger) *MarketDiscovery {
	return &MarketDiscovery{
		gammaClient: gammaClient,
		config:      config,
		logger:      logger,
		markets:     make(map[string]*api.Market),
		tokenMap:    make(map[string]string),
	}
}

func (md *MarketDiscovery) DiscoverMarkets(ctx context.Context) error {
	md.logger.Info("Starting market discovery...")

	markets, err := md.gammaClient.GetBTCMarkets(ctx)
	if err != nil {
		return err
	}

	md.mu.Lock()
	defer md.mu.Unlock()

	for _, market := range markets {
		tokenIDs, err := market.ParseTokenIDs()
		if err != nil {
			md.logger.Error("Failed to parse token IDs",
				zap.String("market", market.ID),
				zap.Error(err),
			)
			continue
		}

		md.markets[market.ID] = &market

		for _, tokenID := range tokenIDs {
			md.tokenMap[tokenID] = market.ID
		}

		md.logger.Info("Discovered market",
			zap.String("id", market.ID),
			zap.String("question", market.Question),
			zap.String("liquidity", market.Liquidity),
			zap.String("volume", market.Volume),
			zap.Strings("tokens", tokenIDs),
		)
	}

	md.logger.Info("Market discovery complete",
		zap.Int("total_markets", len(md.markets)),
		zap.Int("total_tokens", len(md.tokenMap)),
	)

	return nil
}

func (md *MarketDiscovery) GetMarket(marketID string) (*api.Market, bool) {
	md.mu.RLock()
	defer md.mu.RUnlock()
	market, ok := md.markets[marketID]
	return market, ok
}

func (md *MarketDiscovery) GetMarketByToken(tokenID string) (*api.Market, bool) {
	md.mu.RLock()
	defer md.mu.RUnlock()
	marketID, ok := md.tokenMap[tokenID]
	if !ok {
		return nil, false
	}
	market, ok := md.markets[marketID]
	return market, ok
}

func (md *MarketDiscovery) GetAllMarkets() []*api.Market {
	md.mu.RLock()
	defer md.mu.RUnlock()

	markets := make([]*api.Market, 0, len(md.markets))
	for _, market := range md.markets {
		markets = append(markets, market)
	}
	return markets
}

func (md *MarketDiscovery) GetActiveTokens() []string {
	md.mu.RLock()
	defer md.mu.RUnlock()

	tokens := make([]string, 0, len(md.tokenMap))
	for tokenID := range md.tokenMap {
		tokens = append(tokens, tokenID)
	}
	return tokens
}

func (md *MarketDiscovery) RunPeriodicDiscovery(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	md.logger.Info("Starting periodic market discovery",
		zap.Duration("interval", interval),
	)

	for {
		select {
		case <-ctx.Done():
			md.logger.Info("Stopping periodic market discovery")
			return
		case <-ticker.C:
			if err := md.DiscoverMarkets(ctx); err != nil {
				md.logger.Error("Failed to discover markets", zap.Error(err))
			}
		}
	}
}
