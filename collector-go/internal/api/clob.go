package api

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

type CLOBClient struct {
	baseURL string
	client  *http.Client
}

type Orderbook struct {
	MarketID  string      `json:"market_id"`
	AssetID   string      `json:"asset_id"`
	Bids      []OrderLevel `json:"bids"`
	Asks      []OrderLevel `json:"asks"`
	Timestamp time.Time   `json:"timestamp"`
}

type OrderLevel struct {
	Price float64 `json:"price"`
	Size  float64 `json:"size"`
}

type Midpoint struct {
	MarketID  string    `json:"market_id"`
	Midpoint  float64   `json:"midpoint"`
	Timestamp time.Time `json:"timestamp"`
}

type Spread struct {
	MarketID  string    `json:"market_id"`
	Spread    float64   `json:"spread"`
	Timestamp time.Time `json:"timestamp"`
}

type PricePoint struct {
	Timestamp time.Time `json:"timestamp"`
	Price     float64   `json:"price"`
	Volume    float64   `json:"volume"`
}

func NewCLOBClient(baseURL string) *CLOBClient {
	return &CLOBClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 10 * time.Second,
		},
	}
}

func (c *CLOBClient) GetOrderbook(tokenID string) (*Orderbook, error) {
	url := fmt.Sprintf("%s/book?token_id=%s", c.baseURL, tokenID)
	
	resp, err := c.client.Get(url)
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

func (c *CLOBClient) GetMidpoint(tokenID string) (*Midpoint, error) {
	url := fmt.Sprintf("%s/midpoint?token_id=%s", c.baseURL, tokenID)
	
	resp, err := c.client.Get(url)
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

func (c *CLOBClient) GetSpread(tokenID string) (*Spread, error) {
	url := fmt.Sprintf("%s/spread?token_id=%s", c.baseURL, tokenID)
	
	resp, err := c.client.Get(url)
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

func (c *CLOBClient) GetPriceHistory(tokenID string, interval string) ([]PricePoint, error) {
	url := fmt.Sprintf("%s/price-history?token_id=%s&interval=%s", c.baseURL, tokenID, interval)
	
	resp, err := c.client.Get(url)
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
		bestBid = orderbook.Bids[0].Price
		bidSize = orderbook.Bids[0].Size
	}
	if len(orderbook.Asks) > 0 {
		bestAsk = orderbook.Asks[0].Price
		askSize = orderbook.Asks[0].Size
	}
	return
}
