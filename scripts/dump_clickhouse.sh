#!/bin/bash
set -e

DUMP_DIR=/home/ardiannurcahya/clickhouse_dump
mkdir -p "$DUMP_DIR"

echo "Listing tables in polymarket database..."
tables=$(docker exec polymarket-clickhouse clickhouse-client -q "SHOW TABLES FROM polymarket" | tr -d '\r')

for table in $tables; do
  echo "Dumping table: $table"
  docker exec polymarket-clickhouse clickhouse-client -q "SELECT * FROM polymarket.$table" --format Native > "$DUMP_DIR/$table.native"
done

echo "Compressing dump..."
tar -czvf /home/ardiannurcahya/clickhouse_dump.tar.gz -C /home/ardiannurcahya clickhouse_dump
echo "Dump completed and compressed successfully!"
