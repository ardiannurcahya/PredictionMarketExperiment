package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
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

type MarketEvent struct {
	ID         string `json:"id"`
	Slug       string `json:"slug"`
	Title      string `json:"title"`
	SeriesSlug string `json:"seriesSlug"`
	ClosedTime string `json:"closedTime"`
}

type Market struct {
	ID             string        `json:"id"`
	Question       string        `json:"question"`
	Description    string        `json:"description"`
	Outcomes       string        `json:"outcomes"`
	OutcomePrices  string        `json:"outcomePrices"`
	Volume         string        `json:"volume"`
	Liquidity      string        `json:"liquidity"`
	StartDate      string        `json:"startDate"`
	EndDate        string        `json:"endDate"`
	Closed         bool          `json:"closed"`
	ClosedTime     string        `json:"closedTime"`
	Active         bool          `json:"active"`
	Tags           []string      `json:"tags"`
	ConditionID    string        `json:"conditionId"`
	TokenIDs       string        `json:"clobTokenIds"`
	Slug           string        `json:"slug"`
	Spread         float64       `json:"spread"`
	BestBid        float64       `json:"bestBid"`
	BestAsk        float64       `json:"bestAsk"`
	LastTradePrice float64       `json:"lastTradePrice"`
	Events         []MarketEvent `json:"events"`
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
	// Only 5m and 15m BTC series exist on Polymarket.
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

func (c *GammaClient) GetMarketsByIDs(ctx context.Context, ids []string) ([]Market, error) {
	if len(ids) == 0 {
		return nil, nil
	}
	if err := c.limiter.Wait(ctx); err != nil {
		return nil, fmt.Errorf("rate limit wait failed: %w", err)
	}

	var parts []string
	for _, id := range ids {
		parts = append(parts, fmt.Sprintf("id=%s", id))
	}

	url := fmt.Sprintf("%s/markets?%s&limit=%d&closed=true", c.baseURL, strings.Join(parts, "&"), len(ids))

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

type Resolution struct {
	MarketID   string
	Winner     string
	Slug       string
	ResolvedAt string
	SeriesSlug string
}

func (m *Market) ParseResolution() *Resolution {
	if !m.Closed {
		return nil
	}

	prices, err := m.ParseOutcomePrices()
	if err != nil || len(prices) != 2 {
		return nil
	}

	outcomes, err := m.ParseOutcomes()
	if err != nil || len(outcomes) != 2 {
		return nil
	}

	var winner string
	if prices[0] > prices[1] {
		winner = outcomes[0]
	} else if prices[1] > prices[0] {
		winner = outcomes[1]
	} else {
		return nil
	}

	resolvedAt := m.ClosedTime
	if resolvedAt == "" && len(m.Events) > 0 {
		resolvedAt = m.Events[0].ClosedTime
	}

	r := &Resolution{
		MarketID:   m.ID,
		Winner:     winner,
		ResolvedAt: resolvedAt,
		Slug:       m.Slug,
	}

	if len(m.Events) > 0 {
		r.SeriesSlug = m.Events[0].SeriesSlug
	}

	return r
}

func (c *GammaClient) GetResolvedMarkets(ctx context.Context, marketIDs []string) ([]Resolution, error) {
	const batchSize = 50
	var resolutions []Resolution

	for i := 0; i < len(marketIDs); i += batchSize {
		end := i + batchSize
		if end > len(marketIDs) {
			end = len(marketIDs)
		}
		chunk := marketIDs[i:end]

		markets, err := c.GetMarketsByIDs(ctx, chunk)
		if err != nil {
			c.logger.Error("Failed to fetch markets chunk",
				zap.Error(err),
				zap.Int("offset", i),
				zap.Int("chunk_size", len(chunk)),
			)
			continue
		}

		for _, m := range markets {
			r := m.ParseResolution()
			if r != nil {
				resolutions = append(resolutions, *r)
			}
		}
	}
	return resolutions, nil
}
