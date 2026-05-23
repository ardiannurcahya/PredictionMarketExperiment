"""Position tracking"""

import json
from datetime import datetime
from typing import Optional, Any
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger()


@dataclass
class PositionTracker:
    """Track and persist positions"""

    positions: dict[str, dict] = field(default_factory=dict)

    def add_position(self, position_id: str, position_data: dict):
        """Add a position to tracking"""
        self.positions[position_id] = {
            **position_data,
            "added_at": datetime.utcnow().isoformat(),
        }
        logger.info("Added position to tracker", id=position_id)

    def update_position(self, position_id: str, updates: dict):
        """Update position data"""
        if position_id in self.positions:
            self.positions[position_id].update(updates)
            logger.info("Updated position", id=position_id)

    def remove_position(self, position_id: str):
        """Remove position from tracking"""
        if position_id in self.positions:
            del self.positions[position_id]
            logger.info("Removed position from tracker", id=position_id)

    def get_position(self, position_id: str) -> Optional[dict]:
        """Get position data"""
        return self.positions.get(position_id)

    def get_all_positions(self) -> dict[str, dict]:
        """Get all positions"""
        return self.positions.copy()

    def get_open_positions(self) -> dict[str, dict]:
        """Get only open positions"""
        return {
            pid: pos for pid, pos in self.positions.items()
            if pos.get("status") == "OPEN"
        }

    def export_to_json(self) -> str:
        """Export positions to JSON"""
        return json.dumps(self.positions, indent=2, default=str)

    def import_from_json(self, json_str: str):
        """Import positions from JSON"""
        self.positions = json.loads(json_str)
