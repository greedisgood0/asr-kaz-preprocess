"""Cloudflare R2 (S3-compatible) audio file downloader."""

import concurrent.futures
import os
from pathlib import Path
from typing import List, Optional

import boto3
from tqdm import tqdm


class R2Fetcher:
    """Download WAV files from a Cloudflare R2 bucket.

    R2 uses an S3-compatible API. The endpoint URL has the form:
        https://<account-id>.r2.cloudflarestorage.com

    Credentials can be passed directly or via environment variables
    R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.

    Example:
        fetcher = R2Fetcher(
            endpoint_url="https://abc123.r2.cloudflarestorage.com",
            bucket="my-audio-bucket",
        )
        fetcher.download_wav_files(prefix="kaz/raw/", local_dir=Path("/data/raw"))
    """

    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
    ) -> None:
        key = access_key_id or os.environ.get("R2_ACCESS_KEY_ID")
        secret = secret_access_key or os.environ.get("R2_SECRET_ACCESS_KEY")
        if not key or not secret:
            raise ValueError(
                "R2 credentials not provided. Pass --r2-access-key-id / "
                "--r2-secret-access-key or set R2_ACCESS_KEY_ID / "
                "R2_SECRET_ACCESS_KEY environment variables."
            )

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=key,
            aws_secret_access_key=secret,
            region_name="auto",
        )

    def list_wav_keys(self, prefix: str = "") -> List[str]:
        """Return all object keys ending in .wav under the given prefix."""
        keys: List[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key: str = obj["Key"]
                if key.lower().endswith(".wav"):
                    keys.append(key)
        return keys

    def download_wav_files(
        self,
        prefix: str = "",
        local_dir: Path = Path("."),
        workers: int = 4,
    ) -> List[Path]:
        """Download all .wav files from bucket/prefix to local_dir.

        Directory structure relative to *prefix* is preserved.

        Args:
            prefix: Object key prefix (folder path) within the bucket.
            local_dir: Local directory to download files into.
            workers: Number of parallel download threads.

        Returns:
            List of local Path objects for downloaded files.
        """
        local_dir.mkdir(parents=True, exist_ok=True)

        keys = self.list_wav_keys(prefix)
        if not keys:
            print(
                f"No WAV files found in R2 bucket '{self.bucket}'"
                f" with prefix='{prefix}'"
            )
            return []

        print(f"Found {len(keys)} WAV file(s) in R2. Downloading …")

        def _download(key: str) -> Path:
            # Preserve relative path beneath the prefix
            rel = key[len(prefix):].lstrip("/")
            dest = local_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.client.download_file(self.bucket, key, str(dest))
            return dest

        downloaded: List[Path] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_download, k): k for k in keys}
            with tqdm(total=len(keys), unit="file", desc="R2 download") as pbar:
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        downloaded.append(fut.result())
                    except Exception as exc:
                        print(f"  [error] {futures[fut]}: {exc}")
                    pbar.update(1)

        print(f"Downloaded {len(downloaded)} / {len(keys)} files to {local_dir}")
        return downloaded
