package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"

	"github.com/polymarket-trading/collector-go/internal/api"
	"github.com/polymarket-trading/collector-go/internal/collector"
	"github.com/polymarket-trading/collector-go/internal/config"
	"github.com/polymarket-trading/collector-go/internal/publisher"
	"github.com/polymarket-trading/collector-go/internal/storage"
)

type App struct {
	config     *config.Config
	logger     *zap.Logger
	discovery  *collector.MarketDiscovery
	polling    *collector.PollingManager
	publisher  *publisher.RedisPublisher
	consumer   *storage.ClickHouseConsumer
	resolution *collector.ResolutionCollector
	server     *http.Server
}

func NewApp(cfg *config.Config, logger *zap.Logger) (*App, error) {
	gammaClient := api.NewGammaClient(cfg.Polymarket.GammaAPIURL, logger)
	clobClient := api.NewCLOBClient(cfg.Polymarket.CLOBAPIURL, logger)
	dataClient := api.NewDataClient(cfg.Polymarket.DataAPIURL, logger)

	pub, err := publisher.NewRedisPublisher(cfg.Redis.URL, logger)
	if err != nil {
		return nil, fmt.Errorf("failed to create redis publisher: %w", err)
	}

	consumer, err := storage.NewClickHouseConsumer(cfg, logger)
	if err != nil {
		return nil, fmt.Errorf("failed to create clickhouse consumer: %w", err)
	}

	discovery := collector.NewMarketDiscovery(gammaClient, cfg, logger)
	polling := collector.NewPollingManager(clobClient, dataClient, discovery, pub, cfg, logger)
	resolution := collector.NewResolutionCollector(gammaClient, discovery, consumer, logger)

	return &App{
		config:     cfg,
		logger:     logger,
		discovery:  discovery,
		polling:    polling,
		publisher:  pub,
		consumer:   consumer,
		resolution: resolution,
	}, nil
}

func (a *App) Start(ctx context.Context) error {
	a.logger.Info("Starting Polymarket Collector...")

	if err := a.discovery.DiscoverMarkets(ctx); err != nil {
		return fmt.Errorf("initial market discovery failed: %w", err)
	}

	go a.discovery.RunPeriodicDiscovery(ctx, 5*time.Minute)

	go a.startHealthServer()

	// Start ClickHouse consumer
	var consumerWg sync.WaitGroup
	consumerWg.Add(1)
	go func() {
		defer consumerWg.Done()
		if err := a.consumer.Start(ctx); err != nil {
			a.logger.Error("ClickHouse consumer error", zap.Error(err))
		}
	}()

	// Start polling
	var pollingWg sync.WaitGroup
	pollingWg.Add(1)
	go func() {
		defer pollingWg.Done()
		a.polling.StartPolling(ctx)
	}()

	// Start resolution collector
	go a.resolution.Run(ctx)

	a.logger.Info("Collector started successfully")

	<-ctx.Done()
	a.logger.Info("Shutting down collector...")

	pollingWg.Wait()
	consumerWg.Wait()

	return nil
}

func (a *App) startHealthServer() {
	mux := http.NewServeMux()

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"status":"healthy"}`))
	})

	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		markets := a.discovery.GetAllMarkets()
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(fmt.Sprintf(`{"markets":%d}`, len(markets))))
	})

	a.server = &http.Server{
		Addr:    ":9100",
		Handler: mux,
	}

	a.logger.Info("Starting health server", zap.String("addr", ":9100"))
	if err := a.server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		a.logger.Error("Health server error", zap.Error(err))
	}
}

func (a *App) Stop() {
	if a.server != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		a.server.Shutdown(ctx)
	}

	a.polling.StopAll()

	if a.consumer != nil {
		a.consumer.Close()
	}

	if a.publisher != nil {
		a.publisher.Close()
	}
}

func main() {
	logConfig := zap.Config{
		Level:            zap.NewAtomicLevelAt(zap.InfoLevel),
		Development:      false,
		Encoding:         "json",
		OutputPaths:      []string{"stdout"},
		ErrorOutputPaths: []string{"stdout"},
		EncoderConfig: zapcore.EncoderConfig{
			TimeKey:        "timestamp",
			LevelKey:       "level",
			NameKey:        "logger",
			CallerKey:      "caller",
			MessageKey:     "message",
			StacktraceKey:  "stacktrace",
			LineEnding:     zapcore.DefaultLineEnding,
			EncodeLevel:    zapcore.LowercaseLevelEncoder,
			EncodeTime:     zapcore.ISO8601TimeEncoder,
			EncodeDuration: zapcore.SecondsDurationEncoder,
			EncodeCaller:   zapcore.ShortCallerEncoder,
		},
	}

	logger, err := logConfig.Build()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Failed to initialize logger: %v\n", err)
		os.Exit(1)
	}
	defer logger.Sync()

	cfgPath := os.Getenv("CONFIG_PATH")
	if cfgPath == "" {
		cfgPath = "../../config.yaml"
	}

	cfg, err := config.Load(cfgPath)
	if err != nil {
		logger.Fatal("Failed to load config", zap.Error(err))
	}

	level, err := zapcore.ParseLevel(cfg.Logging.Level)
	if err == nil {
		logConfig.Level.SetLevel(level)
	}

	app, err := NewApp(cfg, logger)
	if err != nil {
		logger.Fatal("Failed to create app", zap.Error(err))
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		sig := <-sigChan
		logger.Info("Received signal", zap.String("signal", sig.String()))
		cancel()
		app.Stop()
	}()

	if err := app.Start(ctx); err != nil {
		logger.Fatal("App failed", zap.Error(err))
	}

	logger.Info("Collector stopped")
}
