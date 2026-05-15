package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"go.uber.org/zap"
	"golang.org/x/time/rate"
)

type DataClient struct {
	baseURL string
	client  *http.Client
	logger  *zap.Logger
	limiter *rate.Limiter
}

type Trade struct {
	ID        string      `json:"id"`
	MarketID  string      `json:"market_id"`
	Outcome   string      `json:"outcome"`
	Price     interface{} `json:"price"`     // Can be string or number
	Size      interface{} `json:"size"`      // Can be string or number
	Side      string      `json:"side"`
	Timestamp interface{} `json:"timestamp"` // Can be string or number
}

type OpenInterest struct {
	MarketID     string      `json:"market_id"`
	OpenInterest interface{} `json:"open_interest"`
	Timestamp    interface{} `json:"timestamp"`
}

type Activity struct {
	MarketID    string      `json:"market_id"`
	Volume24h   interface{} `json:"volume_24h"`
	Trades24h   interface{} `json:"trades_24h"`
	PriceChange interface{} `json:"price_change_24h"`
}

func NewDataClient(baseURL string, logger *zap.Logger) *DataClient {
	return &DataClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
		logger:  logger,
		limiter: rate.NewLimiter(rate.Limit(10), 20), // 10 requests per second, burst 20
	}
}

func (c *DataClient) GetTrades(ctx context.Context, marketID string, limit int) ([]Trade, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/trades?market=%s&limit=%d", c.baseURL, marketID, limit)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch trades: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var trades []Trade
	if err := json.NewDecoder(resp.Body).Decode(&trades); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	c.logger.Debug("Fetched trades",
		zap.String("market_id", marketID),
		zap.Int("count", len(trades)),
	)

	return trades, nil
}

func (c *DataClient) GetOpenInterest(ctx context.Context, marketID string) (*OpenInterest, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/open-interest/%s", c.baseURL, marketID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch open interest: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var oi OpenInterest
	if err := json.NewDecoder(resp.Body).Decode(&oi); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &oi, nil
}

func (c *DataClient) GetActivity(ctx context.Context, marketID string) (*Activity, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/activity?market=%s", c.baseURL, marketID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch activity: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var activity Activity
	if err := json.NewDecoder(resp.Body).Decode(&activity); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &activity, nil
}
