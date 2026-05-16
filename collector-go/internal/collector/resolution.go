package collector

import (
	"context"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/polymarket-trading/collector-go/internal/api"
)

type ResolutionCollector struct {
	gammaClient *api.GammaClient
	discovery   *MarketDiscovery
	consumer    ResolutionWriter
	logger      *zap.Logger
	mu          sync.Mutex
	recorded    map[string]bool
}

type ResolutionWriter interface {
	InsertResolutions(ctx context.Context, resolutions []api.Resolution) error
}

func NewResolutionCollector(
	gammaClient *api.GammaClient,
	discovery *MarketDiscovery,
	consumer ResolutionWriter,
	logger *zap.Logger,
) *ResolutionCollector {
	return &ResolutionCollector{
		gammaClient: gammaClient,
		discovery:   discovery,
		consumer:    consumer,
		logger:      logger,
		recorded:    make(map[string]bool),
	}
}

func (rc *ResolutionCollector) Run(ctx context.Context) {
	rc.logger.Info("Starting resolution collector...")

	ticker := time.NewTicker(60 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			rc.logger.Info("Stopping resolution collector")
			return
		case <-ticker.C:
			rc.checkResolutions(ctx)
		}
	}
}

func (rc *ResolutionCollector) checkResolutions(ctx context.Context) {
	markets := rc.discovery.GetAllMarkets()
	if len(markets) == 0 {
		return
	}

	var ids []string
	for _, m := range markets {
		rc.mu.Lock()
		alreadyRecorded := rc.recorded[m.ID]
		rc.mu.Unlock()
		if !alreadyRecorded {
			ids = append(ids, m.ID)
		}
	}

	if len(ids) == 0 {
		return
	}

	resolved, err := rc.gammaClient.GetResolvedMarkets(ctx, ids)
	if err != nil {
		rc.logger.Error("Failed to fetch resolved markets",
			zap.Error(err),
			zap.Int("query_count", len(ids)),
		)
		return
	}

	if len(resolved) == 0 {
		return
	}

	if err := rc.consumer.InsertResolutions(ctx, resolved); err != nil {
		rc.logger.Error("Failed to store resolutions",
			zap.Error(err),
		)
		return
	}

	rc.mu.Lock()
	for _, r := range resolved {
		rc.recorded[r.MarketID] = true
	}
	rc.mu.Unlock()

	for _, r := range resolved {
		rc.logger.Info("Market resolved",
			zap.String("market_id", r.MarketID),
			zap.String("winner", r.Winner),
			zap.String("series", r.SeriesSlug),
		)
	}
}
