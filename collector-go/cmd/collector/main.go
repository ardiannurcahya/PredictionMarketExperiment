package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/parser"
	"github.com/polymarket-trading/collector-go/internal/publisher"
)

type Collector struct {
	gammaClient *api.GammaClient
	clobClient  *api.CLOBClient
	dataClient  *api.DataClient
	publisher   *publisher.RedisPublisher
	config      *config.Config
	logger      *zap.Logger
	mu          sync.RWMutex
	markets     map[string]*api.Market
}

func NewCollector(cfg *config.Config, logger *zap.Logger) (*Collector, error) {
	gammaClient := api.NewGammaClient(cfg.Polymarket.GammaAPIURL)
	clobClient := api.NewCLOBClient(cfg.Polymarket.CLOBAPIURL)
	dataClient := api.NewDataClient(cfg.Polymarket.DataAPIURL)

	pub, err := publisher.NewRedisPublisher(cfg.Redis.URL, logger)
	if err != nil {
		return nil, fmt.Errorf("failed to create redis publisher: %w", err)
	}

	return &Collector{
		gammaClient: gammaClient,
		clobClient:  clobClient,
		dataClient:  dataClient,
		publisher:   pub,
		config:      cfg,
		logger:      logger,
		markets:     make(map[string]*api.Market),
	}, nil
}

func (c *Collector) DiscoverMarkets(ctx context.Context) error {
	c.logger.Info("Discovering BTC markets...")

	markets, err := c.gammaClient.GetMarkets("btc")
	if err != nil {
		return fmt.Errorf("failed to discover markets: %w", err)
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	for _, market := range markets {
		if market.Active && !market.Closed {
			c.markets[market.ID] = &market
			c.logger.Info("Found active market",
				zap.String("id", market.ID),
				zap.String("question", market.Question),
				zap.Float64("liquidity", market.Liquidity),
				zap.Float64("volume", market.Volume),
			)
		}
	}

	c.logger.Info("Market discovery complete", zap.Int("count", len(c.markets)))
	return nil
}

func (c *Collector) PollOrderbook(ctx context.Context, marketID, tokenID, outcome string) {
	marketCfg, ok := c.config.Polymarket.Markets["btc_5m"]
	if !ok {
		marketCfg = config.Market{
			PollInterval: 10 * time.Second,
		}
	}

	ticker := time.NewTicker(marketCfg.PollInterval)
	defer ticker.Stop()

	c.logger.Info("Starting orderbook polling",
		zap.String("market", marketID),
		zap.String("outcome", outcome),
		zap.Duration("interval", marketCfg.PollInterval),
	)

	for {
		select {
		case <-ctx.Done():
			c.logger.Info("Stopping orderbook polling", zap.String("market", marketID))
			return
		case <-ticker.C:
			orderbook, err := c.clobClient.GetOrderbook(tokenID)
			if err != nil {
				c.logger.Error("Failed to fetch orderbook",
					zap.String("market", marketID),
					zap.Error(err),
				)
				continue
			}

			bestBid, bestAsk, bidSize, askSize := api.GetBestBidAsk(orderbook)

			event := parser.ParseOrderbook(marketID, outcome, bestBid, bestAsk, bidSize, askSize)

			if err := c.publisher.PublishOrderbook(ctx, event); err != nil {
				c.logger.Error("Failed to publish orderbook",
					zap.String("market", marketID),
					zap.Error(err),
				)
			}
		}
	}
}

func (c *Collector) PollTrades(ctx context.Context, marketID string) {
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	c.logger.Info("Starting trade polling", zap.String("market", marketID))

	var lastTradeID string

	for {
		select {
		case <-ctx.Done():
			c.logger.Info("Stopping trade polling", zap.String("market", marketID))
			return
		case <-ticker.C:
			trades, err := c.dataClient.GetTrades(marketID, 100)
			if err != nil {
				c.logger.Error("Failed to fetch trades",
					zap.String("market", marketID),
					zap.Error(err),
				)
				continue
			}

			for _, trade := range trades {
				if trade.ID <= lastTradeID {
					continue
				}

				event := parser.ParseTrade(
					marketID,
					trade.Outcome,
					trade.ID,
					trade.Price,
					trade.Size,
					trade.Side,
				)

				if err := c.publisher.PublishTrade(ctx, event); err != nil {
					c.logger.Error("Failed to publish trade",
						zap.String("market", marketID),
						zap.Error(err),
					)
				}
			}

			if len(trades) > 0 {
				lastTradeID = trades[len(trades)-1].ID
			}
		}
	}
}

func (c *Collector) Run(ctx context.Context) error {
	c.logger.Info("Starting Polymarket Collector...")

	if err := c.DiscoverMarkets(ctx); err != nil {
		return fmt.Errorf("failed to discover markets: %w", err)
	}

	var wg sync.WaitGroup

	c.mu.RLock()
	for marketID, market := range c.markets {
		wg.Add(2)
		go func(mid string, m *api.Market) {
			defer wg.Done()
			c.PollOrderbook(ctx, mid, mid, "UP")
		}(marketID, market)

		go func(mid string) {
			defer wg.Done()
			c.PollTrades(ctx, mid)
		}(marketID)
	}
	c.mu.RUnlock()

	c.logger.Info("All polling goroutines started", zap.Int("markets", len(c.markets)))

	ticker := time.NewTicker(5 * time.Minute)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			c.logger.Info("Shutting down collector...")
			wg.Wait()
			return nil
		case <-ticker.C:
			c.logger.Info("Refreshing market discovery...")
			if err := c.DiscoverMarkets(ctx); err != nil {
				c.logger.Error("Failed to refresh markets", zap.Error(err))
			}
		}
	}
}

func main() {
	logConfig := zap.Config{
		Level:            zap.NewAtomicLevelAt(zap.InfoLevel),
		Development:      false,
		Encoding:         "json",
		OutputPaths:      []string{"stdout"},
		ErrorOutputPaths: []string{"stdout"},
		EncoderConfig: zapcore.EncoderConfig{
			TimeKey:        "timestamp",
			LevelKey:       "level",
			NameKey:        "logger",
			CallerKey:      "caller",
			MessageKey:     "message",
			StacktraceKey:  "stacktrace",
			LineEnding:     zapcore.DefaultLineEnding,
			EncodeLevel:    zapcore.LowercaseLevelEncoder,
			EncodeTime:     zapcore.ISO8601TimeEncoder,
			EncodeDuration: zapcore.SecondsDurationEncoder,
			EncodeCaller:   zapcore.ShortCallerEncoder,
		},
	}

	logger, err := logConfig.Build()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Failed to initialize logger: %v\n", err)
		os.Exit(1)
	}
	defer logger.Sync()

	cfgPath := os.Getenv("CONFIG_PATH")
	if cfgPath == "" {
		cfgPath = "../../config.yaml"
	}

	cfg, err := config.Load(cfgPath)
	if err != nil {
		logger.Fatal("Failed to load config", zap.Error(err))
	}

	level, err := zapcore.ParseLevel(cfg.Logging.Level)
	if err == nil {
		logConfig.Level.SetLevel(level)
	}

	collector, err := NewCollector(cfg, logger)
	if err != nil {
		logger.Fatal("Failed to create collector", zap.Error(err))
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		sig := <-sigChan
		logger.Info("Received signal", zap.String("signal", sig.String()))
		cancel()
	}()

	if err := collector.Run(ctx); err != nil {
		logger.Fatal("Collector failed", zap.Error(err))
	}

	logger.Info("Collector stopped")
}
