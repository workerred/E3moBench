# -*- coding: utf-8 -*-
"""Subtitle service: loads JSON transcript data and provides lookup by filename."""


from config import Config


class SubtitleService:
    """Caches merged JSON data (golden + unlabeled) and serves transcripts."""

    _cache = {}  # {(pool_type, video_filename): transcript_text}

    @classmethod
    def _load_all(cls):
        """Lazy load all JSON files into cache if empty."""
        if cls._cache:
            return

        from services.reference_prior_service import ReferencePriorService
        for pool in Config.POOL_TYPES:
            combined = getattr(Config,f"{pool.upper()}_INFO_JSON_PATH","")
            sources = [combined] if combined else Config.get_info_json_paths(pool)
            for value in sources:
                path = ReferencePriorService.resolve_path(value)
                if path is not None:
                    cls._load_json(path,pool)

    @classmethod
    def _load_json(cls, path, pool_type):
        if not path.exists():
            return
        from services.vad_score_mapper import VADScoreMapper
        data = VADScoreMapper.load_records(path)
        for record in data:
            transcript = (record.get("transcript") or "").strip()

            svn = (record.get("sample_video_name") or "").strip()
            if svn:
                cls._cache[(pool_type, svn)] = transcript

            vid = (record.get("video") or "").strip()
            if vid and vid != svn:
                cls._cache[(pool_type, vid)] = transcript

    @classmethod
    def get_transcript(cls, pool_type, video_filename):
        """Return transcript text for a given video, or empty string."""
        cls._load_all()
        return cls._cache.get((pool_type, video_filename), "")
