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
	Outcomes       string   `json:"outcomes"`
	OutcomePrices  string   `json:"outcomePrices"`
	Volume         string   `json:"volume"`
	Liquidity      string   `json:"liquidity"`
	StartDate      string   `json:"startDate"`
	EndDate        string   `json:"endDate"`
	Closed         bool     `json:"closed"`
	Active         bool     `json:"active"`
	Tags           []string `json:"tags"`
	ConditionID    string   `json:"conditionId"`
	TokenIDs       string   `json:"clobTokenIds"`
	Slug           string   `json:"slug"`
	Spread         float64  `json:"spread"`
	BestBid        float64  `json:"bestBid"`
	BestAsk        float64  `json:"bestAsk"`
	LastTradePrice float64  `json:"lastTradePrice"`
}

type MarketsResponse struct {
	Markets []Market `json:"markets"`
	Total   int      `json:"total"`
}

func (m *Market) ParseOutcomes() ([]string, error) {
	var outcomes []string
	if err := json.Unmarshal([]byte(m.Outcomes), &outcomes); err != nil {
		return nil, fmt.Errorf("failed to parse outcomes: %w", err)
	}
	return outcomes, nil
}

func (m *Market) ParseTokenIDs() ([]string, error) {
	var tokenIDs []string
	if err := json.Unmarshal([]byte(m.TokenIDs), &tokenIDs); err != nil {
		return nil, fmt.Errorf("failed to parse token IDs: %w", err)
	}
	return tokenIDs, nil
}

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
		limiter: rate.NewLimiter(rate.Limit(10), 20),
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

func (c *GammaClient) GetMarketBySlug(ctx context.Context, slug string) (*Market, error) {
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	url := fmt.Sprintf("%s/markets?slug=%s&limit=1", c.baseURL, slug)

	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch market by slug: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(body))
	}

	var markets []Market
	if err := json.NewDecoder(resp.Body).Decode(&markets); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	if len(markets) == 0 {
		return nil, nil
	}

	return &markets[0], nil
}

func (c *GammaClient) GetBTCMarkets(ctx context.Context) ([]Market, error) {
	// BTC UP/DOWN markets use slug pattern: btc-updown-{5m|15m}-{epoch}
	// Epochs are aligned to the timeframe boundary (UTC).
	// 1h series does not exist on Polymarket.
	now := time.Now().Unix()

	type pattern struct {
		tf     string
		period int64
	}
	patterns := []pattern{
		{"5m", 300},
		{"15m", 900},
	}

	var btcMarkets []Market
	seen := make(map[string]bool)

	for _, p := range patterns {
		base := now - (now % p.period)

		c.logger.Info("Searching BTC markets by slug",
			zap.String("timeframe", p.tf),
			zap.Int64("base_epoch", base),
		)

		// Search a window of ±lookback epochs around the current time.
		// Polymarket creates these markets ~24h before start time.
		lookback := int64(6)
		lookahead := int64(12)

		for i := -lookback; i <= lookahead; i++ {
			epoch := base + (i * p.period)

			slug := fmt.Sprintf("btc-updown-%s-%d", p.tf, epoch)
			market, err := c.GetMarketBySlug(ctx, slug)
			if err != nil {
				continue
			}
			if market == nil {
				continue
			}
			if seen[market.ID] {
				continue
			}

			if !market.Active || market.Closed {
				continue
			}

			// Must have exactly 2 tokens
			tokenIDs, err := market.ParseTokenIDs()
			if err != nil || len(tokenIDs) != 2 {
				continue
			}

			seen[market.ID] = true
			btcMarkets = append(btcMarkets, *market)
		}
	}

	c.logger.Info("Discovered BTC UP/DOWN markets by slug",
		zap.Int("total", len(btcMarkets)),
	)

	return btcMarkets, nil
}
