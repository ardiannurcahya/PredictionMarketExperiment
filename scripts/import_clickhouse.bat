@echo off
setlocal enabledelayedexpansion

set DUMP_DIR=C:\work\project\polymarket-trading\data\clickhouse_dump
set DB=polymarket

set TABLES=btc_prices daily_pnl features features_eav labels live_positions market_performance market_resolutions paper_positions polymarket_candles polymarket_orderbook polymarket_trades predictions

for %%T in (%TABLES%) do (
  echo Truncating table: %%T
  docker exec -i polymarket-clickhouse clickhouse-client -q "TRUNCATE TABLE %DB%.%%T"
  
  if exist "%DUMP_DIR%\%%T.native" (
    echo Importing table: %%T
    docker exec -i polymarket-clickhouse clickhouse-client -q "INSERT INTO %DB%.%%T FORMAT Native" < "%DUMP_DIR%\%%T.native"
  ) else (
    echo Warning: %DUMP_DIR%\%%T.native not found!
  )
)

echo Import process completed successfully!
