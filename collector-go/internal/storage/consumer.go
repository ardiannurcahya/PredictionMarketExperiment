package storage

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/redis/go-redis/v9"
	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/parser"
)

type ClickHouseConsumer struct {
	redisClient *redis.Client
	config      *config.Config
	logger      *zap.Logger
	batchSize   int
	flushInterval time.Duration
}

type TradeRecord struct {
	Timestamp time.Time `json:"timestamp"`
	MarketID  string    `json:"market_id"`
	Outcome   string    `json:"outcome"`
	Price     float64   `json:"price"`
	Size      float64   `json:"size"`
	Side      string    `json:"side"`
	TradeID   string    `json:"trade_id"`
}

type OrderbookRecord struct {
	Timestamp time.Time `json:"timestamp"`
	MarketID  string    `json:"market_id"`
	Outcome   string    `json:"outcome"`
	BestBid   float64   `json:"best_bid"`
	BestAsk   float64   `json:"best_ask"`
	BidSize   float64   `json:"bid_size"`
	AskSize   float64   `json:"ask_size"`
	Midpoint  float64   `json:"midpoint"`
	Spread    float64   `json:"spread"`
}

func NewClickHouseConsumer(config *config.Config, logger *zap.Logger) (*ClickHouseConsumer, error) {
	opts, err := redis.ParseURL(config.Redis.URL)
	if err != nil {
		return nil, fmt.Errorf("failed to parse redis url: %w", err)
	}

	redisClient := redis.NewClient(opts)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := redisClient.Ping(ctx).Err(); err != nil {
		return nil, fmt.Errorf("failed to connect to redis: %w", err)
	}

	return &ClickHouseConsumer{
		redisClient:   redisClient,
		config:        config,
		logger:        logger,
		batchSize:     config.ClickHouse.BatchSize,
		flushInterval: config.ClickHouse.FlushInterval,
	}, nil
}

func (c *ClickHouseConsumer) Start(ctx context.Context) error {
	c.logger.Info("Starting ClickHouse consumer...")

	streams := []string{
		c.config.Redis.Streams["trades"],
		c.config.Redis.Streams["orderbook"],
	}

	for _, stream := range streams {
		go c.consumeStream(ctx, stream)
	}

	<-ctx.Done()
	c.logger.Info("Stopping ClickHouse consumer...")

	return nil
}

func (c *ClickHouseConsumer) consumeStream(ctx context.Context, stream string) {
	c.logger.Info("Starting stream consumer",
		zap.String("stream", stream),
	)

	consumerGroup := c.config.Redis.ConsumerGroup
	consumerName := c.config.Redis.ConsumerName

	c.redisClient.XGroupCreateMkStream(ctx, stream, consumerGroup, "0")

	for {
		select {
		case <-ctx.Done():
			return
		default:
			streams, err := c.redisClient.XReadGroup(ctx, &redis.XReadGroupArgs{
				Group:    consumerGroup,
				Consumer: consumerName,
				Streams:  []string{stream, ">"},
				Count:    int64(c.batchSize),
				Block:    5 * time.Second,
			}).Result()

			if err != nil {
				if err != redis.Nil {
					c.logger.Error("Failed to read from stream",
						zap.String("stream", stream),
						zap.Error(err),
					)
				}
				continue
			}

			for _, s := range streams {
				for _, msg := range s.Messages {
					c.processMessage(ctx, stream, msg)
				}
			}
		}
	}
}

func (c *ClickHouseConsumer) processMessage(ctx context.Context, stream string, msg redis.XMessage) {
	data, err := json.Marshal(msg.Values)
	if err != nil {
		c.logger.Error("Failed to marshal message", zap.Error(err))
		return
	}

	switch stream {
	case c.config.Redis.Streams["trades"]:
		var trade parser.TradeEvent
		if err := json.Unmarshal(data, &trade); err != nil {
			c.logger.Error("Failed to unmarshal trade", zap.Error(err))
			return
		}
		c.insertTrade(ctx, trade)

	case c.config.Redis.Streams["orderbook"]:
		var orderbook parser.OrderbookEvent
		if err := json.Unmarshal(data, &orderbook); err != nil {
			c.logger.Error("Failed to unmarshal orderbook", zap.Error(err))
			return
		}
		c.insertOrderbook(ctx, orderbook)
	}

	c.redisClient.XAck(ctx, stream, c.config.Redis.ConsumerGroup, msg.ID)
}

func (c *ClickHouseConsumer) insertTrade(ctx context.Context, trade parser.TradeEvent) {
	c.logger.Debug("Inserting trade",
		zap.String("market_id", trade.MarketID),
		zap.String("outcome", trade.Outcome),
		zap.Float64("price", trade.Price),
	)
}

func (c *ClickHouseConsumer) insertOrderbook(ctx context.Context, orderbook parser.OrderbookEvent) {
	c.logger.Debug("Inserting orderbook",
		zap.String("market_id", orderbook.MarketID),
		zap.String("outcome", orderbook.Outcome),
		zap.Float64("midpoint", orderbook.Midpoint),
	)
}

func (c *ClickHouseConsumer) Close() error {
	return c.redisClient.Close()
}
