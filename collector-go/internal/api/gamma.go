package api

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

type GammaClient struct {
	baseURL string
	client  *http.Client
}

type Market struct {
	ID          string    `json:"id"`
	Question    string    `json:"question"`
	Description string    `json:"description"`
	Outcomes    []string  `json:"outcomes"`
	OutcomePrices []float64 `json:"outcomePrices"`
	Volume      float64   `json:"volume"`
	Liquidity   float64   `json:"liquidity"`
	StartDate   time.Time `json:"startDate"`
	EndDate     time.Time `json:"endDate"`
	Closed      bool      `json:"closed"`
	Active      bool      `json:"active"`
	Tags        []string  `json:"tags"`
}

type MarketsResponse struct {
	Markets []Market `json:"markets"`
	Total   int      `json:"total"`
}

func NewGammaClient(baseURL string) *GammaClient {
	return &GammaClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

func (c *GammaClient) GetMarkets(tag string) ([]Market, error) {
	url := fmt.Sprintf("%s/markets?tag=%s&active=true&closed=false", c.baseURL, tag)
	
	resp, err := c.client.Get(url)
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

func (c *GammaClient) GetMarketByID(marketID string) (*Market, error) {
	url := fmt.Sprintf("%s/markets/%s", c.baseURL, marketID)
	
	resp, err := c.client.Get(url)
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
