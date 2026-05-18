"""Feature Computer Service — entry point.

Consumes Redis streams, computes features incrementally, publishes to Redis
cache and ClickHouse. Exposes health check and Prometheus metrics on port 9105.

Usage:
    python main.py [config_path] [registry_path]
"""

import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

from src.computer.service import FeatureComputer
from src.utils.config import load_config
from src.utils.logger import setup_logging, get_logger
from src.utils.metrics import get_metrics, get_metrics_content_type

logger = get_logger(__name__)


class HealthHandler(BaseHTTPRequestHandler):
    computer: FeatureComputer = None

    def do_GET(self):
        if self.path == "/health":
            self._json_response(200, self.computer.get_health())
        elif self.path == "/metrics":
            data = get_metrics()
            self.send_response(200)
            self.send_header("Content-Type", get_metrics_content_type())
            self.end_headers()
            self.wfile.write(data)
        else:
            self._json_response(404, {"error": "not found"})

    def _json_response(self, code: int, data: dict):
        import json
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # Suppress HTTP access logs; we use structlog


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    registry_path = sys.argv[2] if len(sys.argv) > 2 else None

    config = load_config(config_path)

    setup_logging(
        level=config.logging.level,
        fmt=config.logging.format,
        output=config.logging.output,
    )

    computer = FeatureComputer(config, registry_path)

    # Start health/metrics HTTP server in background thread
    HealthHandler.computer = computer

    class ReuseServer(HTTPServer):
        allow_reuse_address = True

    server = ReuseServer(
        ("0.0.0.0", config.monitoring.metrics_port),
        HealthHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Health server started", port=config.monitoring.metrics_port)

    # Start feature computer (blocks on main loop)
    try:
        computer.start()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
