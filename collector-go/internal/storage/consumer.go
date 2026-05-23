package storage

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/ClickHouse/clickhouse-go/v2"
	"github.com/ClickHouse/clickhouse-go/v2/lib/driver"
	"github.com/redis/go-redis/v9"
	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/parser"
)

type ClickHouseConsumer struct {
	redisClient    *redis.Client
	conn           driver.Conn
	config         *config.Config
	logger         *zap.Logger
	batchSize      int
	flushInterval  time.Duration
	tradeBatch     []TradeRecord
	orderbookBatch []OrderbookRecord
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
	// Connect to Redis
	redisOpts, err := redis.ParseURL(config.Redis.URL)
	if err != nil {
		return nil, fmt.Errorf("failed to parse redis url: %w", err)
	}

	redisClient := redis.NewClient(redisOpts)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := redisClient.Ping(ctx).Err(); err != nil {
		return nil, fmt.Errorf("failed to connect to redis: %w", err)
	}

	// Parse ClickHouse URL - remove http:// prefix if present
	chURL := config.ClickHouse.URL
	chURL = strings.TrimPrefix(chURL, "http://")
	chURL = strings.TrimPrefix(chURL, "https://")

	// Use native protocol port (9000) instead of HTTP (8123)
	// Split host:port and replace port
	parts := strings.Split(chURL, ":")
	if len(parts) == 2 {
		chURL = parts[0] + ":9000"
	}

	// Connect to ClickHouse
	conn, err := clickhouse.Open(&clickhouse.Options{
		Addr: []string{chURL},
		Auth: clickhouse.Auth{
			Database: config.ClickHouse.Database,
			Username: config.ClickHouse.Username,
			Password: config.ClickHouse.Password,
		},
		Settings: clickhouse.Settings{
			"max_execution_time": 60,
		},
		DialTimeout: 10 * time.Second,
		Compression: &clickhouse.Compression{
			Method: clickhouse.CompressionLZ4,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("failed to connect to clickhouse: %w", err)
	}

	// Test connection
	if err := conn.Ping(ctx); err != nil {
		return nil, fmt.Errorf("failed to ping clickhouse: %w", err)
	}

	logger.Info("Connected to ClickHouse",
		zap.String("url", chURL),
		zap.String("database", config.ClickHouse.Database),
	)

	return &ClickHouseConsumer{
		redisClient:    redisClient,
		conn:           conn,
		config:         config,
		logger:         logger,
		batchSize:      config.ClickHouse.BatchSize,
		flushInterval:  config.ClickHouse.FlushInterval,
		tradeBatch:     make([]TradeRecord, 0, config.ClickHouse.BatchSize),
		orderbookBatch: make([]OrderbookRecord, 0, config.ClickHouse.BatchSize),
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

	// Start batch flusher
	go c.flushPeriodically(ctx)

	<-ctx.Done()
	c.logger.Info("Stopping ClickHouse consumer...")

	// Flush remaining batches
	c.flushTradeBatch(ctx)
	c.flushOrderbookBatch(ctx)

	return nil
}

func (c *ClickHouseConsumer) consumeStream(ctx context.Context, stream string) {
	c.logger.Info("Starting stream consumer",
		zap.String("stream", stream),
	)

	consumerGroup := c.config.Redis.ConsumerGroup
	consumerName := c.config.Redis.ConsumerName

	// Create consumer group if not exists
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
	// Convert map values to JSON bytes for unmarshaling
	data, err := json.Marshal(msg.Values)
	if err != nil {
		c.logger.Error("Failed to marshal message", zap.Error(err))
		return
	}

	switch stream {
	case c.config.Redis.Streams["trades"]:
		// Parse trade with flexible types
		var rawTrade map[string]interface{}
		if err := json.Unmarshal(data, &rawTrade); err != nil {
			c.logger.Error("Failed to unmarshal trade", zap.Error(err))
			return
		}

		trade := parser.TradeEvent{
			MarketID:  fmt.Sprintf("%v", rawTrade["market_id"]),
			Outcome:   fmt.Sprintf("%v", rawTrade["outcome"]),
			Price:     parser.ToFloat64(rawTrade["price"]),
			Size:      parser.ToFloat64(rawTrade["size"]),
			Side:      fmt.Sprintf("%v", rawTrade["side"]),
			TradeID:   fmt.Sprintf("%v", rawTrade["trade_id"]),
			Timestamp: parseEventTimestamp(rawTrade, msg.ID),
		}
		c.addTradeToBatch(trade)

	case c.config.Redis.Streams["orderbook"]:
		// Parse orderbook with flexible types
		var rawOrderbook map[string]interface{}
		if err := json.Unmarshal(data, &rawOrderbook); err != nil {
			c.logger.Error("Failed to unmarshal orderbook", zap.Error(err))
			return
		}

		bestBid := parser.ToFloat64(rawOrderbook["best_bid"])
		bestAsk := parser.ToFloat64(rawOrderbook["best_ask"])
		bidSize := parser.ToFloat64(rawOrderbook["bid_size"])
		askSize := parser.ToFloat64(rawOrderbook["ask_size"])
		midpoint := parser.ToFloat64(rawOrderbook["midpoint"])
		spread := parser.ToFloat64(rawOrderbook["spread"])

		orderbook := parser.OrderbookEvent{
			MarketID:  fmt.Sprintf("%v", rawOrderbook["market_id"]),
			Outcome:   fmt.Sprintf("%v", rawOrderbook["outcome"]),
			BestBid:   bestBid,
			BestAsk:   bestAsk,
			BidSize:   bidSize,
			AskSize:   askSize,
			Midpoint:  midpoint,
			Spread:    spread,
			Timestamp: parseEventTimestamp(rawOrderbook, msg.ID),
		}
		c.addOrderbookToBatch(orderbook)
	}

	// Acknowledge message
	c.redisClient.XAck(ctx, stream, c.config.Redis.ConsumerGroup, msg.ID)
}

func parseEventTimestamp(raw map[string]interface{}, streamID string) time.Time {
	for _, key := range []string{"timestamp", "event_time", "published_at"} {
		value, ok := raw[key]
		if !ok || value == nil {
			continue
		}
		text := fmt.Sprintf("%v", value)
		if text == "" {
			continue
		}
		if ts, err := time.Parse(time.RFC3339Nano, text); err == nil {
			return ts.UTC()
		}
		if ts, err := time.Parse("2006-01-02T15:04:05.999999", text); err == nil {
			return ts.UTC()
		}
		if unix, err := strconv.ParseFloat(text, 64); err == nil {
			if unix > 10000000000 {
				unix = unix / 1000
			}
			seconds := int64(unix)
			nanos := int64((unix - float64(seconds)) * 1e9)
			return time.Unix(seconds, nanos).UTC()
		}
	}

	if parts := strings.SplitN(streamID, "-", 2); len(parts) > 0 {
		if millis, err := strconv.ParseInt(parts[0], 10, 64); err == nil {
			return time.UnixMilli(millis).UTC()
		}
	}

	return time.Now().UTC()
}

func (c *ClickHouseConsumer) addTradeToBatch(trade parser.TradeEvent) {
	record := TradeRecord{
		Timestamp: trade.Timestamp,
		MarketID:  trade.MarketID,
		Outcome:   trade.Outcome,
		Price:     trade.Price,
		Size:      trade.Size,
		Side:      trade.Side,
		TradeID:   trade.TradeID,
	}

	c.tradeBatch = append(c.tradeBatch, record)

	if len(c.tradeBatch) >= c.batchSize {
		c.flushTradeBatch(context.Background())
	}
}

func (c *ClickHouseConsumer) addOrderbookToBatch(orderbook parser.OrderbookEvent) {
	record := OrderbookRecord{
		Timestamp: orderbook.Timestamp,
		MarketID:  orderbook.MarketID,
		Outcome:   orderbook.Outcome,
		BestBid:   orderbook.BestBid,
		BestAsk:   orderbook.BestAsk,
		BidSize:   orderbook.BidSize,
		AskSize:   orderbook.AskSize,
		Midpoint:  orderbook.Midpoint,
		Spread:    orderbook.Spread,
	}

	c.orderbookBatch = append(c.orderbookBatch, record)

	if len(c.orderbookBatch) >= c.batchSize {
		c.flushOrderbookBatch(context.Background())
	}
}

func (c *ClickHouseConsumer) flushPeriodically(ctx context.Context) {
	ticker := time.NewTicker(c.flushInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			c.flushTradeBatch(ctx)
			c.flushOrderbookBatch(ctx)
		}
	}
}

func (c *ClickHouseConsumer) flushTradeBatch(ctx context.Context) {
	if len(c.tradeBatch) == 0 {
		return
	}

	batch, err := c.conn.PrepareBatch(ctx, "INSERT INTO polymarket_trades")
	if err != nil {
		c.logger.Error("Failed to prepare trade batch", zap.Error(err))
		return
	}

	for _, record := range c.tradeBatch {
		err := batch.Append(
			record.Timestamp,
			record.MarketID,
			record.Outcome,
			record.Price,
			record.Size,
			record.Side,
			record.TradeID,
		)
		if err != nil {
			c.logger.Error("Failed to append trade record", zap.Error(err))
			continue
		}
	}

	if err := batch.Send(); err != nil {
		c.logger.Error("Failed to send trade batch", zap.Error(err))
		return
	}

	c.logger.Info("Flushed trade batch",
		zap.Int("count", len(c.tradeBatch)),
	)

	c.tradeBatch = c.tradeBatch[:0]
}

func (c *ClickHouseConsumer) flushOrderbookBatch(ctx context.Context) {
	if len(c.orderbookBatch) == 0 {
		return
	}

	batch, err := c.conn.PrepareBatch(ctx, "INSERT INTO polymarket_orderbook")
	if err != nil {
		c.logger.Error("Failed to prepare orderbook batch", zap.Error(err))
		return
	}

	for _, record := range c.orderbookBatch {
		err := batch.Append(
			record.Timestamp,
			record.MarketID,
			record.Outcome,
			record.BestBid,
			record.BestAsk,
			record.BidSize,
			record.AskSize,
			record.Midpoint,
			record.Spread,
		)
		if err != nil {
			c.logger.Error("Failed to append orderbook record", zap.Error(err))
			continue
		}
	}

	if err := batch.Send(); err != nil {
		c.logger.Error("Failed to send orderbook batch", zap.Error(err))
		return
	}

	c.logger.Info("Flushed orderbook batch",
		zap.Int("count", len(c.orderbookBatch)),
	)

	c.orderbookBatch = c.orderbookBatch[:0]
}

func (c *ClickHouseConsumer) Close() error {
	c.conn.Close()
	return c.redisClient.Close()
}

func (c *ClickHouseConsumer) InsertResolutions(ctx context.Context, resolutions []api.Resolution) error {
	if len(resolutions) == 0 {
		return nil
	}

	batch, err := c.conn.PrepareBatch(ctx, "INSERT INTO market_resolutions")
	if err != nil {
		return fmt.Errorf("failed to prepare resolutions batch: %w", err)
	}

	for _, r := range resolutions {
		resolvedAt := time.Now().UTC()
		if r.ResolvedAt != "" {
			if t, err := time.Parse(time.RFC3339, r.ResolvedAt); err == nil {
				resolvedAt = t
			} else if t, err := time.Parse("2006-01-02T15:04:05Z", r.ResolvedAt); err == nil {
				resolvedAt = t
			}
		}
		if err := batch.Append(resolvedAt, r.MarketID, strings.ToUpper(r.Winner), r.SeriesSlug); err != nil {
			c.logger.Error("Failed to append resolution",
				zap.String("market_id", r.MarketID),
				zap.Error(err),
			)
			continue
		}
	}

	if err := batch.Send(); err != nil {
		return fmt.Errorf("failed to send resolutions batch: %w", err)
	}

	c.logger.Info("Inserted market resolutions",
		zap.Int("count", len(resolutions)),
	)
	return nil
}
