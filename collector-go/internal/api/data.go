package api

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

type DataClient struct {
	baseURL string
	client  *http.Client
}

type Trade struct {
	ID        string    `json:"id"`
	MarketID  string    `json:"market_id"`
	Outcome   string    `json:"outcome"`
	Price     float64   `json:"price"`
	Size      float64   `json:"size"`
	Side      string    `json:"side"`
	Timestamp time.Time `json:"timestamp"`
}

type OpenInterest struct {
	MarketID       string    `json:"market_id"`
	OpenInterest   float64   `json:"open_interest"`
	Timestamp      time.Time `json:"timestamp"`
}

type Activity struct {
	MarketID    string  `json:"market_id"`
	Volume24h   float64 `json:"volume_24h"`
	Trades24h   int     `json:"trades_24h"`
	PriceChange float64 `json:"price_change_24h"`
}

func NewDataClient(baseURL string) *DataClient {
	return &DataClient{
		baseURL: baseURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

func (c *DataClient) GetTrades(marketID string, limit int) ([]Trade, error) {
	url := fmt.Sprintf("%s/trades?market=%s&limit=%d", c.baseURL, marketID, limit)
	
	resp, err := c.client.Get(url)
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

	return trades, nil
}

func (c *DataClient) GetOpenInterest(marketID string) (*OpenInterest, error) {
	url := fmt.Sprintf("%s/open-interest/%s", c.baseURL, marketID)
	
	resp, err := c.client.Get(url)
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

func (c *DataClient) GetActivity(marketID string) (*Activity, error) {
	url := fmt.Sprintf("%s/activity?market=%s", c.baseURL, marketID)
	
	resp, err := c.client.Get(url)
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
