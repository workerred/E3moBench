"""Dimension export helpers (v3, no batch concept)."""

import json
from datetime import datetime

from config import Config


class ExportService:
    """Persist dimension snapshots for offline download."""

    @staticmethod
    def export_snapshot(snapshot, pool_type, dimension):
        Config.ensure_runtime_dirs()
        timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        filename = (
            f"dimension_{pool_type}_{dimension}_snapshot_{timestamp}.json"
        )
        target = Config.EXPORTS_DIR / filename
        payload = {**snapshot, "exported_at": datetime.now().isoformat()}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target, payload
