package collector

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/parser"
	"github.com/polymarket-trading/collector-go/internal/publisher"
)

type PollingManager struct {
	clobClient    *api.CLOBClient
	dataClient    *api.DataClient
	discovery     *MarketDiscovery
	publisher     *publisher.RedisPublisher
	config        *config.Config
	logger        *zap.Logger
	mu            sync.RWMutex
	activeTasks   map[string]context.CancelFunc
	polledTokens  map[string]bool
	polledMarkets map[string]bool

	wsConn *websocket.Conn
	wsMu   sync.Mutex
}

type WSEvent struct {
	EventType string      `json:"event_type"`
	Type      string      `json:"type"`
	AssetID   string      `json:"asset_id"`
	Market    string      `json:"market"`
	Bids      []WSApiLevel `json:"bids"`
	Asks      []WSApiLevel `json:"asks"`

	// Flat fields
	Price     interface{} `json:"price"`
	Size      interface{} `json:"size"`
	Side      string      `json:"side"`
	Timestamp interface{} `json:"timestamp"`

	// Nested fields
	Data *WSEventData `json:"data"`
}

type WSEventData struct {
	Price     interface{} `json:"price"`
	Size      interface{} `json:"size"`
	Side      string      `json:"side"`
	Timestamp interface{} `json:"timestamp"`
	TokenID   string      `json:"token_id"`
}

type WSApiLevel struct {
	Price interface{} `json:"price"`
	Size  interface{} `json:"size"`
}

func NewPollingManager(
	clobClient *api.CLOBClient,
	dataClient *api.DataClient,
	discovery *MarketDiscovery,
	publisher *publisher.RedisPublisher,
	config *config.Config,
	logger *zap.Logger,
) *PollingManager {
	return &PollingManager{
		clobClient:    clobClient,
		dataClient:    dataClient,
		discovery:     discovery,
		publisher:     publisher,
		config:        config,
		logger:        logger,
		activeTasks:   make(map[string]context.CancelFunc),
		polledTokens:  make(map[string]bool),
		polledMarkets: make(map[string]bool),
	}
}

func (pm *PollingManager) StartPolling(ctx context.Context) {
	pm.logger.Info("Starting WebSocket polling manager (real-time push mode)...")

	wsURL := os.Getenv("CLOB_WS_URL")
	if wsURL == "" {
		wsURL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
	}

	// Start WebSocket connection management loop
	go pm.manageWebSocketConnection(ctx, wsURL)

	// Keep check if we need to subscribe to newly discovered tokens
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			pm.logger.Info("Stopping polling manager")
			return
		case <-ticker.C:
			pm.subscribeToDiscoveredTokens(ctx)
		}
	}
}

func (pm *PollingManager) manageWebSocketConnection(ctx context.Context, wsURL string) {
	for {
		select {
		case <-ctx.Done():
			return
		default:
		}

		pm.logger.Info("Connecting to Polymarket CLOB WebSocket...", zap.String("url", wsURL))
		conn, _, err := websocket.DefaultDialer.DialContext(ctx, wsURL, nil)
		if err != nil {
			pm.logger.Error("Failed to connect to CLOB WebSocket, retrying in 5s", zap.Error(err))
			select {
			case <-ctx.Done():
				return
			case <-time.After(5 * time.Second):
				continue
			}
		}

		pm.logger.Info("Successfully connected to CLOB WebSocket")

		pm.wsMu.Lock()
		pm.wsConn = conn
		// Reset polled tokens status so we re-subscribe to all active tokens on new connection
		pm.mu.Lock()
		pm.polledTokens = make(map[string]bool)
		pm.mu.Unlock()
		pm.wsMu.Unlock()

		// Start reader loop
		readErrChan := make(chan error, 1)
		go pm.readWebSocketLoop(ctx, conn, readErrChan)

		// Initial subscription to all currently active tokens
		pm.subscribeAllTokens(ctx)

		// Wait for reader failure or context cancellation
		select {
		case <-ctx.Done():
			conn.Close()
			return
		case err := <-readErrChan:
			pm.logger.Error("WebSocket connection error, reconnecting...", zap.Error(err))
			conn.Close()
			select {
			case <-ctx.Done():
				return
			case <-time.After(5 * time.Second):
			}
		}
	}
}

func (pm *PollingManager) subscribeAllTokens(ctx context.Context) {
	tokens := pm.discovery.GetActiveTokens()
	if len(tokens) == 0 {
		pm.logger.Info("No active tokens discovered yet to subscribe")
		return
	}

	pm.logger.Info("Subscribing to active tokens via WebSocket", zap.Int("count", len(tokens)))

	subMsg := map[string]interface{}{
		"type":                   "market",
		"assets_ids":             tokens,
		"custom_feature_enabled": true,
	}

	if err := pm.writeWSJSON(subMsg); err != nil {
		pm.logger.Error("Failed to send subscription message", zap.Error(err))
	} else {
		pm.mu.Lock()
		for _, token := range tokens {
			pm.polledTokens[token] = true
		}
		pm.mu.Unlock()
	}
}

func (pm *PollingManager) subscribeToDiscoveredTokens(ctx context.Context) {
	tokens := pm.discovery.GetActiveTokens()
	var newTokens []string

	pm.mu.Lock()
	for _, token := range tokens {
		if !pm.polledTokens[token] {
			newTokens = append(newTokens, token)
		}
	}
	pm.mu.Unlock()

	if len(newTokens) > 0 {
		pm.logger.Info("Subscribing to newly discovered tokens", zap.Strings("tokens", newTokens))

		subMsg := map[string]interface{}{
			"type":                   "market",
			"assets_ids":             newTokens,
			"custom_feature_enabled": true,
		}

		if err := pm.writeWSJSON(subMsg); err != nil {
			pm.logger.Error("Failed to subscribe to newly discovered tokens", zap.Error(err))
		} else {
			pm.mu.Lock()
			for _, token := range newTokens {
				pm.polledTokens[token] = true
			}
			pm.mu.Unlock()
		}
	}
}

func (pm *PollingManager) writeWSJSON(msg interface{}) error {
	pm.wsMu.Lock()
	defer pm.wsMu.Unlock()
	if pm.wsConn == nil {
		return fmt.Errorf("websocket connection is nil")
	}
	return pm.wsConn.WriteJSON(msg)
}

func (pm *PollingManager) readWebSocketLoop(ctx context.Context, conn *websocket.Conn, errChan chan error) {
	defer func() {
		pm.wsMu.Lock()
		if pm.wsConn == conn {
			pm.wsConn = nil
		}
		pm.wsMu.Unlock()
	}()

	for {
		_, message, err := conn.ReadMessage()
		if err != nil {
			errChan <- err
			return
		}

		// Skip whitespace
		trimmedMsg := message
		for len(trimmedMsg) > 0 && (trimmedMsg[0] == ' ' || trimmedMsg[0] == '\t' || trimmedMsg[0] == '\r' || trimmedMsg[0] == '\n') {
			trimmedMsg = trimmedMsg[1:]
		}

		if len(trimmedMsg) > 0 && trimmedMsg[0] == '[' {
			var events []WSEvent
			if err := json.Unmarshal(message, &events); err != nil {
				pm.logger.Error("Failed to unmarshal WS array message", zap.Error(err))
				continue
			}
			for _, event := range events {
				pm.processSingleWSEvent(ctx, event)
			}
		} else {
			var event WSEvent
			if err := json.Unmarshal(message, &event); err != nil {
				pm.logger.Error("Failed to unmarshal WS object message", zap.Error(err))
				continue
			}
			pm.processSingleWSEvent(ctx, event)
		}
	}
}

func (pm *PollingManager) processSingleWSEvent(ctx context.Context, event WSEvent) {
	evType := event.EventType
	if evType == "" {
		evType = event.Type
	}

	switch evType {
	case "book":
		pm.handleWSBook(ctx, event)
	case "last_trade_price":
		pm.handleWSTrade(ctx, event)
	}
}

func parseEventTimestamp(event WSEvent) time.Time {
	tsRaw := event.Timestamp
	if event.Data != nil && event.Data.Timestamp != nil {
		tsRaw = event.Data.Timestamp
	}
	if tsRaw == nil {
		return time.Now().UTC()
	}
	val := api.ToFloat64(tsRaw)
	if val <= 0 {
		return time.Now().UTC()
	}
	if val > 10_000_000_000 {
		return time.UnixMilli(int64(val)).UTC()
	}
	return time.Unix(int64(val), 0).UTC()
}

func (pm *PollingManager) handleWSBook(ctx context.Context, event WSEvent) {
	tokenID := event.AssetID
	if tokenID == "" {
		return
	}

	market, ok := pm.discovery.GetMarketByToken(tokenID)
	if !ok {
		return
	}

	outcomes, err := market.ParseOutcomes()
	tokenIDs, err := market.ParseTokenIDs()
	if err != nil || len(outcomes) == 0 || len(tokenIDs) == 0 {
		return
	}

	outcome := "UP"
	if len(outcomes) > 1 && len(tokenIDs) > 1 && tokenID == tokenIDs[1] {
		outcome = "DOWN"
	}

	var bestBid, bestAsk, bidSize, askSize float64
	if len(event.Bids) > 0 {
		bestBid = api.ToFloat64(event.Bids[0].Price)
		bidSize = api.ToFloat64(event.Bids[0].Size)
		for _, b := range event.Bids {
			p := api.ToFloat64(b.Price)
			if p > bestBid {
				bestBid = p
				bidSize = api.ToFloat64(b.Size)
			}
		}
	}
	if len(event.Asks) > 0 {
		bestAsk = api.ToFloat64(event.Asks[0].Price)
		askSize = api.ToFloat64(event.Asks[0].Size)
		for _, a := range event.Asks {
			p := api.ToFloat64(a.Price)
			if p < bestAsk {
				bestAsk = p
				askSize = api.ToFloat64(a.Size)
			}
		}
	}

	eventTime := parseEventTimestamp(event)

	bookEvent := parser.ParseOrderbook(
		market.ID,
		outcome,
		bestBid,
		bestAsk,
		bidSize,
		askSize,
		eventTime,
	)

	if err := pm.publisher.PublishOrderbook(ctx, bookEvent); err != nil {
		pm.logger.Error("Failed to publish orderbook from WS", zap.Error(err))
	}
}

func (pm *PollingManager) handleWSTrade(ctx context.Context, event WSEvent) {
	priceRaw := event.Price
	sizeRaw := event.Size
	side := event.Side
	tokenID := event.AssetID

	if event.Data != nil {
		if event.Data.Price != nil {
			priceRaw = event.Data.Price
		}
		if event.Data.Size != nil {
			sizeRaw = event.Data.Size
		}
		if event.Data.Side != "" {
			side = event.Data.Side
		}
		if event.Data.TokenID != "" {
			tokenID = event.Data.TokenID
		}
	}

	if tokenID == "" {
		return
	}

	market, ok := pm.discovery.GetMarketByToken(tokenID)
	if !ok {
		return
	}

	outcomes, err := market.ParseOutcomes()
	tokenIDs, err := market.ParseTokenIDs()
	if err != nil || len(outcomes) == 0 || len(tokenIDs) == 0 {
		return
	}

	outcome := "UP"
	if len(outcomes) > 1 && len(tokenIDs) > 1 && tokenID == tokenIDs[1] {
		outcome = "DOWN"
	}

	price := api.ToFloat64(priceRaw)
	size := api.ToFloat64(sizeRaw)

	eventTime := parseEventTimestamp(event)
	tradeID := fmt.Sprintf("ws_%d", eventTime.UnixNano())

	tradeEvent := parser.ParseTrade(
		market.ID,
		outcome,
		tradeID,
		price,
		size,
		side,
		eventTime,
	)

	if err := pm.publisher.PublishTrade(ctx, tradeEvent); err != nil {
		pm.logger.Error("Failed to publish trade from WS", zap.Error(err))
	}
}

func (pm *PollingManager) StopAll() {
	pm.wsMu.Lock()
	if pm.wsConn != nil {
		pm.wsConn.Close()
		pm.wsConn = nil
	}
	pm.wsMu.Unlock()
}
