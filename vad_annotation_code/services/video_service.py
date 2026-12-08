"""Helpers for resolving OSS-backed video URLs."""

import re

from config import Config


def _natural_sort_key(filename):
    """Extract leading integer from filename for natural (numeric) ordering.

    '0.mp4' -> 0, '10.mp4' -> 10, '100.mp4' -> 100.
    """
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else 0


class VideoService:
    """Build object keys, playback URLs, and video lists for a track."""

    @staticmethod
    def build_object_key(emotion_track, video_filename):
        return f"{Config.get_track_prefix(emotion_track)}{video_filename}"

    @staticmethod
    def build_public_url(emotion_track, video_filename):
        base_url = Config.get_oss_public_base_url()
        if not base_url:
            return ""
        return f"{base_url}/{VideoService.build_object_key(emotion_track, video_filename)}"

    @staticmethod
    def get_video_url(emotion_track, video_filename):
        if not Config.OSS_BUCKET_PUBLIC_BASE_URL and not Config.OSS_USE_SIGNED_URLS:
            return f"/videos/{emotion_track}/{video_filename}"
        signed_url = VideoService.build_signed_url(emotion_track, video_filename)
        if signed_url:
            return signed_url

        public_url = VideoService.build_public_url(emotion_track, video_filename)
        if public_url:
            return public_url
        return f"/videos/{emotion_track}/{video_filename}"

    @staticmethod
    def list_video_filenames(emotion_track):
        object_names = VideoService.list_oss_objects(emotion_track)
        if object_names:
            return object_names
        return Config.get_track_video_files(emotion_track)

    @staticmethod
    def build_signed_url(emotion_track, video_filename):
        if not Config.OSS_USE_SIGNED_URLS:
            return ""
        bucket = VideoService._get_oss_bucket()
        if bucket is None:
            return ""
        return bucket.sign_url(
            "GET",
            VideoService.build_object_key(emotion_track, video_filename),
            Config.OSS_SIGNED_URL_EXPIRE_SECONDS,
        )

    @staticmethod
    def list_oss_objects(emotion_track):
        bucket = VideoService._get_oss_bucket()
        if bucket is None:
            return []

        try:
            import oss2
        except ImportError:
            return []

        prefix = Config.get_track_prefix(emotion_track)
        filenames = []
        for obj in oss2.ObjectIterator(bucket, prefix=prefix):
            key = getattr(obj, "key", "")
            if not key or key.endswith("/"):
                continue
            if not key.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                continue
            filenames.append(key.removeprefix(prefix))
        return sorted(filenames, key=_natural_sort_key)

    @staticmethod
    def _get_oss_bucket():
        if not (
            Config.OSS_ENDPOINT
            and Config.OSS_BUCKET
            and Config.OSS_ACCESS_KEY_ID
            and Config.OSS_ACCESS_KEY_SECRET
        ):
            return None

        try:
            import oss2
        except ImportError:
            return None

        auth = oss2.Auth(Config.OSS_ACCESS_KEY_ID, Config.OSS_ACCESS_KEY_SECRET)
        return oss2.Bucket(auth, Config.OSS_ENDPOINT, Config.OSS_BUCKET)
