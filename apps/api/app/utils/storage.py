from __future__ import annotations

import io
import os
import socket
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import get_settings

settings = get_settings()

LOCAL_STORAGE_DIR = Path("./storage_data")


def _is_minio_reachable() -> bool:
    """Quick TCP check to see if MinIO endpoint is reachable."""
    try:
        parsed = urlparse(settings.STORAGE_ENDPOINT or "http://localhost:9000")
        host = parsed.hostname or "localhost"
        port = parsed.port or 9000
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except Exception:
        return False


class StorageService:
    """
    S3-compatible storage service wrapping boto3.
    Includes automatic local disk fallback if MinIO/S3 endpoint is offline.
    """

    def __init__(self):
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.STORAGE_ENDPOINT,
            aws_access_key_id=settings.STORAGE_ACCESS_KEY,
            aws_secret_access_key=settings.STORAGE_SECRET_KEY,
            region_name=settings.STORAGE_REGION,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 1, "mode": "standard"},
            ),
            use_ssl=settings.STORAGE_USE_SSL,
        )
        self.bucket = settings.STORAGE_BUCKET
        if not LOCAL_STORAGE_DIR.exists():
            LOCAL_STORAGE_DIR.mkdir(parents=True)

    # ── Bucket ────────────────────────────────────────────────────────────────
    async def ensure_bucket(self) -> None:
        """Create the bucket if it does not exist."""
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._ensure_bucket_sync)

    def _ensure_bucket_sync(self) -> None:
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in ("404", "NoSuchBucket"):
                try:
                    self._client.create_bucket(Bucket=self.bucket)
                except Exception:
                    pass
        except Exception:
            pass

    # ── Upload ────────────────────────────────────────────────────────────────
    async def upload_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        metadata: Optional[dict] = None,
    ) -> str:
        """Upload raw bytes to S3 or local disk fallback."""
        import asyncio
        loop = asyncio.get_event_loop()

        def _do_upload():
            try:
                extra_args: dict = {"ContentType": content_type}
                if metadata:
                    extra_args["Metadata"] = {k: str(v) for k, v in metadata.items()}
                self._client.upload_fileobj(
                    io.BytesIO(data), self.bucket, key, ExtraArgs=extra_args
                )
            except Exception:
                # Local disk fallback
                dest = LOCAL_STORAGE_DIR / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)

        await loop.run_in_executor(None, _do_upload)
        return key

    async def upload_fileobj(
        self,
        key: str,
        fileobj: io.IOBase,
        content_type: str = "application/octet-stream",
    ) -> str:
        data = fileobj.read()
        return await self.upload_bytes(key, data, content_type=content_type)

    # ── Download ──────────────────────────────────────────────────────────────
    async def download_bytes(self, key: str) -> bytes:
        import asyncio
        loop = asyncio.get_event_loop()

        def _do_download():
            try:
                buf = io.BytesIO()
                self._client.download_fileobj(self.bucket, key, buf)
                buf.seek(0)
                return buf.read()
            except Exception:
                # Local disk fallback
                dest = LOCAL_STORAGE_DIR / key
                if dest.exists():
                    return dest.read_bytes()
                raise FileNotFoundError(f"Object {key} not found in S3 or local storage")

        return await loop.run_in_executor(None, _do_download)

    # ── Delete ────────────────────────────────────────────────────────────────
    async def delete(self, key: str) -> None:
        import asyncio
        loop = asyncio.get_event_loop()

        def _do_delete():
            try:
                self._client.delete_object(Bucket=self.bucket, Key=key)
            except Exception:
                dest = LOCAL_STORAGE_DIR / key
                if dest.exists():
                    dest.unlink()

        await loop.run_in_executor(None, _do_delete)

    async def delete_prefix(self, prefix: str) -> int:
        import asyncio
        loop = asyncio.get_event_loop()

        def _delete_sync() -> int:
            count = 0
            try:
                paginator = self._client.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                    objects = page.get("Contents", [])
                    if objects:
                        self._client.delete_objects(
                            Bucket=self.bucket,
                            Delete={"Objects": [{"Key": o["Key"]} for o in objects]},
                        )
                        count += len(objects)
            except Exception:
                dest_dir = LOCAL_STORAGE_DIR / prefix
                if dest_dir.exists():
                    for f in dest_dir.glob("**/*"):
                        if f.is_file():
                            f.unlink()
                            count += 1
            return count

        return await loop.run_in_executor(None, _delete_sync)

    # ── Signed URLs ───────────────────────────────────────────────────────────
    async def get_signed_url(
        self, key: str, expiry: Optional[int] = None
    ) -> Optional[str]:
        """Generate pre-signed GET URL or local API download URL if MinIO is offline."""
        import asyncio
        loop = asyncio.get_event_loop()
        ttl = expiry or settings.SIGNED_URL_EXPIRY

        def _get_url():
            # First check if MinIO is reachable — if not, skip pre-signed URL
            if not _is_minio_reachable():
                # Check if file exists locally
                local_path = LOCAL_STORAGE_DIR / key
                if local_path.exists():
                    return None  # Signal: use local API endpoint
                return None
            try:
                return self._client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": key},
                    ExpiresIn=ttl,
                )
            except Exception:
                return None  # Signal: use local API endpoint

        result = await loop.run_in_executor(None, _get_url)
        return result  # May be None — callers that need a URL should use get_export_signed_url

    async def get_export_signed_url(self, key: str) -> str:
        """Return MinIO pre-signed URL or local FastAPI download URL as fallback."""
        import asyncio
        loop = asyncio.get_event_loop()
        ttl = settings.EXPORT_URL_EXPIRY

        def _get_url():
            if not _is_minio_reachable():
                # MinIO is offline — serve via local FastAPI endpoint
                # key format: exports/<job_id>/dataset_<fmt>.zip
                parts = key.split("/")
                job_id = parts[1] if len(parts) >= 2 else key
                return f"http://localhost:8000/api/exports/{job_id}/download"
            try:
                return self._client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": key},
                    ExpiresIn=ttl,
                )
            except Exception:
                parts = key.split("/")
                job_id = parts[1] if len(parts) >= 2 else key
                return f"http://localhost:8000/api/exports/{job_id}/download"

        return await loop.run_in_executor(None, _get_url)

    # ── Presigned POST ────────────────────────────────────────────────────────
    async def create_presigned_post(
        self, key: str, content_type: str, max_size_bytes: int
    ) -> dict:
        import asyncio
        loop = asyncio.get_event_loop()

        def _create():
            try:
                return self._client.generate_presigned_post(
                    Bucket=self.bucket,
                    Key=key,
                    Fields={"Content-Type": content_type},
                    Conditions=[
                        {"Content-Type": content_type},
                        ["content-length-range", 1, max_size_bytes],
                    ],
                    ExpiresIn=900,
                )
            except Exception:
                return {
                    "url": f"{settings.STORAGE_ENDPOINT}/{self.bucket}",
                    "fields": {"key": key, "Content-Type": content_type},
                }

        return await loop.run_in_executor(None, _create)

    # ── Stats ─────────────────────────────────────────────────────────────────
    async def get_bucket_size_bytes(self, prefix: str = "") -> int:
        import asyncio
        loop = asyncio.get_event_loop()

        def _sum_sync() -> int:
            total = 0
            try:
                paginator = self._client.get_paginator("list_objects_v2")
                kwargs: dict = {"Bucket": self.bucket}
                if prefix:
                    kwargs["Prefix"] = prefix
                for page in paginator.paginate(**kwargs):
                    for obj in page.get("Contents", []):
                        total += obj.get("Size", 0)
            except Exception:
                p = LOCAL_STORAGE_DIR / prefix if prefix else LOCAL_STORAGE_DIR
                if p.exists():
                    for f in p.glob("**/*"):
                        if f.is_file():
                            total += f.stat().st_size
            return total

        return await loop.run_in_executor(None, _sum_sync)


_storage_instance: Optional[StorageService] = None


def get_storage() -> StorageService:
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = StorageService()
    return _storage_instance
