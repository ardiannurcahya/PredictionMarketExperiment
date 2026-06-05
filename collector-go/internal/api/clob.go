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

type CLOBClient struct {
	baseURL string
	client  *http.Client
	logger  *zap.Logger
	limiter *rate.Limiter
}

type Orderbook struct {
	MarketID  string       `json:"market_id"`
	AssetID   string       `json:"asset_id"`
	Bids      []OrderLevel `json:"bids"`
	Asks      []OrderLevel `json:"asks"`
	Timestamp interface{}  `json:"timestamp"` // Can be string or number
}

type OrderLevel struct {
	Price interface{} `json:"price"` // Can be string or number
	Size  interface{} `json:"size"`  // Can be string or number
}

type Midpoint struct {
	MarketID  string      `json:"market_id"`
	Midpoint  interface{} `json:"midpoint"`
	Timestamp interface{} `json:"timestamp"`
}

type Spread struct {
	MarketID  string      `json:"market_id"`
	Spread    interface{} `json:"spread"`
	Timestamp interface{} `json:"timestamp"`
}

type PricePoint struct {
	Timestamp interface{} `json:"timestamp"`
	Price     interface{} `json:"price"`
	Volume    interface{} `json:"volume"`
}

// ToFloat64 converts interface{} to float64
func ToFloat64(v interface{}) float64 {
	switch val := v.(type) {
	case float64:
		return val
	case string:
		var f float64
		fmt.Sscanf(val, "%f", &f)
		return f
	case json.Number:
		f, _ := val.Float64()
		return f
	default:
		return 0
	}
}

func NewCLOBClient(baseURL string, logger *zap.Logger) *CLOBClient {
	return &CLOBClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 10 * time.Second,
		},
		logger:  logger,
		limiter: rate.NewLimiter(rate.Limit(20), 50), // 20 requests per second, burst 50
	}
}

func (c *CLOBClient) GetOrderbook(ctx context.Context, tokenID string) (*Orderbook, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/book?token_id=%s", c.baseURL, tokenID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch orderbook: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var orderbook Orderbook
	if err := json.NewDecoder(resp.Body).Decode(&orderbook); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &orderbook, nil
}

func (c *CLOBClient) GetMidpoint(ctx context.Context, tokenID string) (*Midpoint, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/midpoint?token_id=%s", c.baseURL, tokenID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch midpoint: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var midpoint Midpoint
	if err := json.NewDecoder(resp.Body).Decode(&midpoint); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &midpoint, nil
}

func (c *CLOBClient) GetSpread(ctx context.Context, tokenID string) (*Spread, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/spread?token_id=%s", c.baseURL, tokenID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch spread: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var spread Spread
	if err := json.NewDecoder(resp.Body).Decode(&spread); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &spread, nil
}

func (c *CLOBClient) GetPriceHistory(ctx context.Context, tokenID string, interval string) ([]PricePoint, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/price-history?token_id=%s&interval=%s", c.baseURL, tokenID, interval)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch price history: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var prices []PricePoint
	if err := json.NewDecoder(resp.Body).Decode(&prices); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return prices, nil
}

func GetBestBidAsk(orderbook *Orderbook) (bestBid, bestAsk, bidSize, askSize float64) {
	if len(orderbook.Bids) > 0 {
		bestBid = ToFloat64(orderbook.Bids[0].Price)
		bidSize = ToFloat64(orderbook.Bids[0].Size)
		for _, b := range orderbook.Bids {
			p := ToFloat64(b.Price)
			if p > bestBid {
				bestBid = p
				bidSize = ToFloat64(b.Size)
			}
		}
	}
	if len(orderbook.Asks) > 0 {
		bestAsk = ToFloat64(orderbook.Asks[0].Price)
		askSize = ToFloat64(orderbook.Asks[0].Size)
		for _, a := range orderbook.Asks {
			p := ToFloat64(a.Price)
			if p < bestAsk {
				bestAsk = p
				askSize = ToFloat64(a.Size)
			}
		}
	}
	return
}
