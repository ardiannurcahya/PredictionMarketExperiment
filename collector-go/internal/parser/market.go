package parser

import (
	"encoding/json"
	"fmt"
	"time"
)

type TradeEvent struct {
	MarketID  string    `json:"market_id"`
	Outcome   string    `json:"outcome"`
	Price     float64   `json:"price"`
	Size      float64   `json:"size"`
	Side      string    `json:"side"`
	TradeID   string    `json:"trade_id"`
	Timestamp time.Time `json:"timestamp"`
}

type OrderbookEvent struct {
	MarketID  string    `json:"market_id"`
	Outcome   string    `json:"outcome"`
	BestBid   float64   `json:"best_bid"`
	BestAsk   float64   `json:"best_ask"`
	BidSize   float64   `json:"bid_size"`
	AskSize   float64   `json:"ask_size"`
	Midpoint  float64   `json:"midpoint"`
	Spread    float64   `json:"spread"`
	Timestamp time.Time `json:"timestamp"`
}

type MarketState struct {
	MarketID         string    `json:"market_id"`
	Timeframe        string    `json:"timeframe"`
	Outcome          string    `json:"outcome"`
	CurrentOdds      float64   `json:"current_odds"`
	Volume24h        float64   `json:"volume_24h"`
	OpenInterest     float64   `json:"open_interest"`
	TimeToResolution float64   `json:"time_to_resolution"`
	Timestamp        time.Time `json:"timestamp"`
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

func ParseTrade(marketID, outcome, tradeID string, price, size float64, side string, timestamp time.Time) *TradeEvent {
	return &TradeEvent{
		MarketID:  marketID,
		Outcome:   outcome,
		Price:     price,
		Size:      size,
		Side:      side,
		TradeID:   tradeID,
		Timestamp: timestamp,
	}
}

func ParseOrderbook(marketID, outcome string, bestBid, bestAsk, bidSize, askSize float64, timestamp time.Time) *OrderbookEvent {
	midpoint := (bestBid + bestAsk) / 2
	spread := bestAsk - bestBid

	return &OrderbookEvent{
		MarketID:  marketID,
		Outcome:   outcome,
		BestBid:   bestBid,
		BestAsk:   bestAsk,
		BidSize:   bidSize,
		AskSize:   askSize,
		Midpoint:  midpoint,
		Spread:    spread,
		Timestamp: timestamp,
	}
}

func ParseMarketState(marketID, timeframe, outcome string, currentOdds, volume24h, openInterest, timeToResolution float64) *MarketState {
	return &MarketState{
		MarketID:         marketID,
		Timeframe:        timeframe,
		Outcome:          outcome,
		CurrentOdds:      currentOdds,
		Volume24h:        volume24h,
		OpenInterest:     openInterest,
		TimeToResolution: timeToResolution,
		Timestamp:        time.Now().UTC(),
	}
}
