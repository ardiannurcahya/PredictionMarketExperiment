package config

import (
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

type Config struct {
	Environment string          `yaml:"environment"`
	Polymarket  PolymarketConfig `yaml:"polymarket"`
	Redis       RedisConfig      `yaml:"redis"`
	ClickHouse  ClickHouseConfig `yaml:"clickhouse"`
	Logging     LoggingConfig    `yaml:"logging"`
}

type PolymarketConfig struct {
	GammaAPIURL string            `yaml:"gamma_api_url"`
	DataAPIURL  string            `yaml:"data_api_url"`
	CLOBAPIURL  string            `yaml:"clob_api_url"`
	Markets     map[string]Market `yaml:"markets"`
}

type Market struct {
	Tag          string        `yaml:"tag"`
	Timeframe    string        `yaml:"timeframe"`
	PollInterval time.Duration `yaml:"poll_interval"`
	MinLiquidity float64       `yaml:"min_liquidity"`
	MinVolume    int           `yaml:"min_volume"`
	MaxSpread    float64       `yaml:"max_spread"`
}

type RedisConfig struct {
	URL           string            `yaml:"url"`
	Streams       map[string]string `yaml:"streams"`
	ConsumerGroup string            `yaml:"consumer_group"`
	ConsumerName  string            `yaml:"consumer_name"`
}

type ClickHouseConfig struct {
	URL          string        `yaml:"url"`
	Database     string        `yaml:"database"`
	Username     string        `yaml:"username"`
	Password     string        `yaml:"password"`
	BatchSize    int           `yaml:"batch_size"`
	FlushInterval time.Duration `yaml:"flush_interval"`
}

type LoggingConfig struct {
	Level  string `yaml:"level"`
	Format string `yaml:"format"`
	Output string `yaml:"output"`
	File   string `yaml:"file"`
}

func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	cfg := &Config{}
	if err := yaml.Unmarshal(data, cfg); err != nil {
		return nil, err
	}

	return cfg, nil
}
