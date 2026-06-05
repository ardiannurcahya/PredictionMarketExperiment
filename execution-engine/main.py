import asyncio
import os
import sys
import structlog
from src.executor import LiveExecutionAgent

# Configure structured logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer() if os.getenv("LOG_FORMAT", "text") == "json" else structlog.dev.ConsoleRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

async def main():
    logger.info("Initializing Polymarket Live Execution Service...")
    
    agent = LiveExecutionAgent()
    try:
        await agent.start()
    except KeyboardInterrupt:
        logger.info("Service interrupted by user. Exiting cleanly...")
    except Exception as e:
        logger.critical("Fatal error occurred in service", error=str(e))
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
