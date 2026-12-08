# Prior builder: converts external metadata into seed items and initial score priors.
"""Resolve configurable metadata files and assemble deduplicated pool initialization."""

from pathlib import Path

from config import Config
from services.vad_score_mapper import VADScoreMapper


class ReferencePriorService:
    """Adapt combined release files or legacy split files into fixed Anchor/candidate states."""

    @staticmethod
    def resolve_path(path_value):
        path_text = (path_value or "").strip()
        if not path_text:
            return None

        path = Path(path_text)
        if path.is_absolute():
            return path if path.exists() else None

        base_candidate = Config.BASE_DIR / path
        if base_candidate.exists():
            return base_candidate

        data_candidate = Config.DATA_DIR / path
        if data_candidate.exists():
            return data_candidate

        return None

    @classmethod
    def load_all_reference_data(cls, pool_type):
        """Load one perspective and build percentile mappings separately for all VAD dimensions.
        
        A configured combined INFO_JSON_PATH takes precedence over split metadata
        paths. Exclude Anchor video IDs from ordinary seeds to prevent duplicates."""
        if not Config.validate_pool_type(pool_type):
            raise ValueError(f"Invalid pool_type: {pool_type}")
        combined = getattr(Config, f"{pool_type.upper()}_INFO_JSON_PATH", "")
        paths = (combined,combined) if combined else Config.get_info_json_paths(pool_type)
        golden_path, anno_path = [cls.resolve_path(x) for x in paths]
        if golden_path is None or anno_path is None:
            raise FileNotFoundError("Configure combined INFO_JSON_PATH or both legacy metadata paths")
        golden_items,_ = VADScoreMapper.build_golden_anchor_items(golden_path,pool_type)
        if not golden_items:
            raise ValueError("No anchors found: use anchor_type=golden_anchor + final_VAD, or golden_vad")
        bounds = {}
        annotations = []
        anchor_names = {x["video_filename"] for x in golden_items}
        for dim in Config.DIMENSIONS:
            bounds[dim] = VADScoreMapper.compute_percentile_bounds(VADScoreMapper.collect_z_scores_for_pool(anno_path,dim))
            annotations.extend(x for x in VADScoreMapper.build_annotation_items(anno_path,pool_type,dim,bounds)
                               if x["video_filename"] not in anchor_names)
        return {"golden_items":golden_items,"annotation_items":annotations,"percentile_bounds":bounds}

    @classmethod
    def build_seed_items_for_dimension(cls, pool_type, dimension):
        """Return validated Anchor and candidate seeds for exactly one of the six subtasks."""
        if not Config.validate_dimension(dimension):
            raise ValueError(f"Invalid dimension: {dimension}")
        data = cls.load_all_reference_data(pool_type)
        items = [x for x in data["golden_items"]+data["annotation_items"] if x["dimension"]==dimension]
        if len(items)<2:
            raise ValueError("At least two usable videos are required")
        return items

    @classmethod
    def load_metadata_records(cls,pool_type):
        combined = getattr(Config,f"{pool_type.upper()}_INFO_JSON_PATH","")
        sources = [combined] if combined else list(Config.get_info_json_paths(pool_type))
        records = {}
        for value in sources:
            path = cls.resolve_path(value)
            if path is None:
                raise FileNotFoundError(f"Metadata file not found: {value}")
            for row in VADScoreMapper.load_records(path):
                key = str(row.get("sample_video_name") or row.get("video"))
                records.setdefault(key,row)
        return list(records.values())
