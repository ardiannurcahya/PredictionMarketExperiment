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

type GammaClient struct {
	baseURL string
	client  *http.Client
	logger  *zap.Logger
	limiter *rate.Limiter
}

type Market struct {
	ID             string   `json:"id"`
	Question       string   `json:"question"`
	Description    string   `json:"description"`
	Outcomes       string   `json:"outcomes"`      // JSON string like "[\"Yes\", \"No\"]"
	OutcomePrices  string   `json:"outcomePrices"`  // JSON string like "[\"0.535\", \"0.465\"]"
	Volume         string   `json:"volume"`
	Liquidity      string   `json:"liquidity"`
	StartDate      string   `json:"startDate"`
	EndDate        string   `json:"endDate"`
	Closed         bool     `json:"closed"`
	Active         bool     `json:"active"`
	Tags           []string `json:"tags"`
	ConditionID    string   `json:"conditionId"`
	TokenIDs       string   `json:"clobTokenIds"`   // JSON string like "[\"token1\", \"token2\"]"
	Spread         float64  `json:"spread"`
	BestBid        float64  `json:"bestBid"`
	BestAsk        float64  `json:"bestAsk"`
	LastTradePrice float64  `json:"lastTradePrice"`
}

type MarketsResponse struct {
	Markets []Market `json:"markets"`
	Total   int      `json:"total"`
}

// ParseOutcomes parses the JSON string outcomes into a slice
func (m *Market) ParseOutcomes() ([]string, error) {
	var outcomes []string
	if err := json.Unmarshal([]byte(m.Outcomes), &outcomes); err != nil {
		return nil, fmt.Errorf("failed to parse outcomes: %w", err)
	}
	return outcomes, nil
}

// ParseTokenIDs parses the JSON string token IDs into a slice
func (m *Market) ParseTokenIDs() ([]string, error) {
	var tokenIDs []string
	if err := json.Unmarshal([]byte(m.TokenIDs), &tokenIDs); err != nil {
		return nil, fmt.Errorf("failed to parse token IDs: %w", err)
	}
	return tokenIDs, nil
}

// ParseOutcomePrices parses the JSON string outcome prices into a slice
func (m *Market) ParseOutcomePrices() ([]float64, error) {
	var pricesStr []string
	if err := json.Unmarshal([]byte(m.OutcomePrices), &pricesStr); err != nil {
		return nil, fmt.Errorf("failed to parse outcome prices: %w", err)
	}
	
	prices := make([]float64, len(pricesStr))
	for i, s := range pricesStr {
		var p float64
		if _, err := fmt.Sscanf(s, "%f", &p); err != nil {
			return nil, fmt.Errorf("failed to parse price %s: %w", s, err)
		}
		prices[i] = p
	}
	return prices, nil
}

func NewGammaClient(baseURL string, logger *zap.Logger) *GammaClient {
	return &GammaClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
		logger:  logger,
		limiter: rate.NewLimiter(rate.Limit(10), 20), // 10 requests per second, burst 20
	}
}

func (c *GammaClient) GetMarkets(ctx context.Context, tag string) ([]Market, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/markets?tag=%s&active=true&closed=false&limit=100", c.baseURL, tag)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch markets: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var markets []Market
	if err := json.NewDecoder(resp.Body).Decode(&markets); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	c.logger.Info("Fetched markets from Gamma API",
		zap.String("tag", tag),
		zap.Int("count", len(markets)),
	)

	return markets, nil
}

func (c *GammaClient) GetMarketByID(ctx context.Context, marketID string) (*Market, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/markets/%s", c.baseURL, marketID)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch market: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var market Market
	if err := json.NewDecoder(resp.Body).Decode(&market); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &market, nil
}

func (c *GammaClient) GetBTCMarkets(ctx context.Context) ([]Market, error) {
	markets, err := c.GetMarkets(ctx, "btc")
	if err != nil {
		return nil, err
	}

	var btcMarkets []Market
	for _, market := range markets {
		if market.Active && !market.Closed {
			btcMarkets = append(btcMarkets, market)
		}
	}

	c.logger.Info("Filtered active BTC markets",
		zap.Int("total", len(markets)),
		zap.Int("active", len(btcMarkets)),
	)

	return btcMarkets, nil
}
