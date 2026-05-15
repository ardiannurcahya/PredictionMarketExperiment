package publisher

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/redis/go-redis/v9"
	"go.uber.org/zap"
)

type RedisPublisher struct {
	client *redis.Client
	logger *zap.Logger
}

type StreamMessage struct {
	Stream string      `json:"stream"`
	Data   interface{} `json:"data"`
}

func NewRedisPublisher(url string, logger *zap.Logger) (*RedisPublisher, error) {
	opts, err := redis.ParseURL(url)
	if err != nil {
		return nil, fmt.Errorf("failed to parse redis url: %w", err)
	}

	client := redis.NewClient(opts)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := client.Ping(ctx).Err(); err != nil {
		return nil, fmt.Errorf("failed to connect to redis: %w", err)
	}

	logger.Info("Connected to Redis", zap.String("url", url))

	return &RedisPublisher{
		client: client,
		logger: logger,
	}, nil
}

func (p *RedisPublisher) Publish(ctx context.Context, stream string, data interface{}) error {
	jsonData, err := json.Marshal(data)
	if err != nil {
		return fmt.Errorf("failed to marshal data: %w", err)
	}

	var values map[string]interface{}
	if err := json.Unmarshal(jsonData, &values); err != nil {
		return fmt.Errorf("failed to unmarshal to map: %w", err)
	}

	values["published_at"] = time.Now().UTC().Format(time.RFC3339Nano)

	msg := &redis.XAddArgs{
		Stream: stream,
		Values: values,
	}

	id, err := p.client.XAdd(ctx, msg).Result()
	if err != nil {
		p.logger.Error("Failed to publish to stream",
			zap.String("stream", stream),
			zap.Error(err),
		)
		return fmt.Errorf("failed to publish to stream: %w", err)
	}

	p.logger.Debug("Published message",
		zap.String("stream", stream),
		zap.String("id", id),
	)

	return nil
}

func (p *RedisPublisher) PublishTrade(ctx context.Context, trade interface{}) error {
	return p.Publish(ctx, "market:trades", trade)
}

func (p *RedisPublisher) PublishOrderbook(ctx context.Context, orderbook interface{}) error {
	return p.Publish(ctx, "market:orderbook", orderbook)
}

func (p *RedisPublisher) PublishMarketState(ctx context.Context, state interface{}) error {
	return p.Publish(ctx, "market:market_state", state)
}

func (p *RedisPublisher) Close() error {
	return p.client.Close()
}

func (p *RedisPublisher) HealthCheck(ctx context.Context) error {
	return p.client.Ping(ctx).Err()
}
