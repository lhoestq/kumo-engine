# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face Hub implementation for fsutil, built on ``HfFileSystem``.

Read/write access to Hub repositories and buckets through the ``hf://``
URI scheme (see :class:`~io_utils.fsutil.uri.HfURI`)::

    hf://datasets/<repo_id>[@<revision>]/<path>
    hf://spaces/<repo_id>/<path>
    hf://buckets/<bucket_id>/<path>
    hf://<repo_id>/<path>              # models

Every operation delegates to ``huggingface_hub.HfFileSystem``, the Hub's
fsspec filesystem, which handles authentication (``HF_TOKEN`` or
``hf auth login``), listing caches, xet/http downloads and commits.
``fsutil.pyarrow_filesystem()`` wraps this filesystem in
``PyFileSystem(FSSpecHandler(...))``, so PyArrow - and with it the kumo
connectors - reads ``hf://`` paths directly, the way it reads ADLS.
"""
import gzip
import shutil
from contextlib import contextmanager
from datetime import datetime
from typing import BinaryIO, Generator, List, Optional, TextIO

from huggingface_hub import HfFileSystem

from io_utils.fsutil import api
from io_utils.fsutil.common import (
    DEFAULT_DATA_VERSION,
    fsExceptionHandler,
)
from io_utils.fsutil.uri import HfURI, ParseURI

# huggingface_hub caches HfFileSystem instances; auth is resolved lazily
# from the environment or the locally saved token on every call.
_FS = HfFileSystem()


def copy_file(src: str, dst: str) -> None:
    """Copy between Hub and local paths (or between two Hub paths)."""
    src_uri, dst_uri = ParseURI(src), ParseURI(dst)
    if isinstance(src_uri, HfURI) and isinstance(dst_uri, HfURI):
        _FS.copy(src_uri.as_url(), dst_uri.as_url())
    elif isinstance(src_uri, HfURI):
        _FS.get(src_uri.as_url(), dst_uri.path, recursive=True)
    elif isinstance(dst_uri, HfURI):
        _FS.put(src_uri.path, dst_uri.as_url(), recursive=True)
    else:
        raise NotImplementedError(
            f'impl_hf.copy_file got non-hf endpoints: {src} -> {dst}')


@contextmanager
def _open(url: str, mode: str, compression: bool = False,
          encoding: Optional[str] = None) -> Generator:
    """Open a Hub file for reading ('r') or writing ('w'), gzip-aware."""
    if compression or 'b' in mode:
        raw = _FS.open(url, mode[0] + 'b')
    else:
        raw = _FS.open(url, mode[0] + 't', encoding=encoding)
    try:
        if compression:
            with gzip.GzipFile(fileobj=raw, mode=mode[0] + 'b') as gz:
                yield gz
        else:
            yield raw
    finally:
        raw.close()


# ---------------------------------------------------------------------------
# Existence and metadata
# ---------------------------------------------------------------------------


@api.exists.register
@fsExceptionHandler
def exists(uri: HfURI) -> bool:
    return _FS.exists(uri.as_url())


@api.isdir.register
@fsExceptionHandler
def isdir(uri: HfURI) -> bool:
    return _FS.isdir(uri.as_url())


@api.filesize.register
@fsExceptionHandler
def filesize(uri: HfURI) -> Optional[int]:
    try:
        info = _FS.info(uri.as_url())
    except FileNotFoundError:
        return None
    return info['size'] if info['type'] == 'file' else None


@api.object_identity.register
@fsExceptionHandler
def object_identity(uri: HfURI) -> api.ObjectIdentity:
    """Identity of one Hub file: blob id (repos) or etag (buckets)."""
    info = _FS.info(uri.as_url())
    if info['type'] != 'file':
        raise FileNotFoundError(uri.as_url())
    etag = info.get('etag')
    return api.ObjectIdentity(
        size=info.get('size'),
        etag=etag,
        version=etag or info.get('blob_id'),
    )


@api.get_last_modified_time.register
@fsExceptionHandler
def get_last_modified_time(uri: HfURI, suffix: Optional[str] = None) -> float:
    # Only buckets track per-file timestamps; git-backed repos report
    # DEFAULT_DATA_VERSION, like other backends without native metadata.
    modified = _FS.info(uri.as_url()).get('last_modified')
    if modified is None:
        return DEFAULT_DATA_VERSION
    if isinstance(modified, datetime):
        return modified.timestamp()
    return float(datetime.fromisoformat(str(modified).replace('Z', '+00:00')))


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


@api.read_binary.register
@fsExceptionHandler
def read_binary(uri: HfURI, compression: bool) -> bytes:
    with _open(uri.as_url(), 'rb', compression) as f:
        return f.read()


@api.read_text.register
@fsExceptionHandler
def read_text(uri: HfURI, compression: bool,
              encoding: Optional[str] = None) -> str:
    with _open(uri.as_url(), 'r', compression, encoding) as f:
        return f.read()


@api._get_if_present.register
@fsExceptionHandler
def get_if_present(uri: HfURI) -> Optional[bytes]:
    if not _FS.exists(uri.as_url()):
        return None
    return read_binary(uri, compression=False)


@api._get_binary_handle.register
@fsExceptionHandler
def get_binary_handle(uri: HfURI, mode: str,
                      compression: bool = False) -> Generator[BinaryIO, None,
                                                              None]:
    with _open(uri.as_url(), mode[0] + 'b', compression) as f:
        yield f


@api._get_handle.register
@fsExceptionHandler
def get_handle(uri: HfURI, mode: str,
               compression: bool = False) -> Generator[TextIO, None, None]:
    with _open(uri.as_url(), mode[0], compression) as f:
        yield f


# ---------------------------------------------------------------------------
# Listings
# ---------------------------------------------------------------------------


@api._listdir_detail.register
@fsExceptionHandler
def listdir_detail(uri: HfURI,
                   max_items: Optional[int] = None) -> list[api.PathDetail]:
    # No trailing slash on directories, matching impl_local and what
    # kumo.connector.file_connector._scan_dataset_files expects.
    entries = sorted(_FS.ls(uri.as_url(), detail=True),
                     key=lambda entry: entry['name'])
    return [api.PathDetail(path=f'hf://{entry["name"]}',
                           is_directory=entry['type'] == 'directory')
            for entry in entries[:max_items]]


@api._listdir.register
@fsExceptionHandler
def listdir(uri: HfURI, max_items: Optional[int] = None) -> list[str]:
    return [entry.path for entry in listdir_detail(uri, max_items)]


@api.dirsize.register
@fsExceptionHandler
def dirsize(uri: HfURI) -> int:
    return sum(entry['size'] for entry
               in _FS.find(uri.as_url(), detail=True).values())


@api._contains_subdir.register
@fsExceptionHandler
def contains_subdir(uri: HfURI) -> bool:
    return any(entry['type'] == 'directory'
               for entry in _FS.ls(uri.as_url(), detail=True))


# ---------------------------------------------------------------------------
# Writes (Hub commits; requires write permission on the repo/bucket)
# ---------------------------------------------------------------------------


@api.makedirs.register
@fsExceptionHandler
def makedirs(uri: HfURI, exist_ok: bool = False) -> None:
    _FS.mkdirs(uri.as_url(), exist_ok=exist_ok)


@api.rm.register
@fsExceptionHandler
def rm(uri: HfURI, ignore_errors: bool = False,
       include: Optional[List[str]] = None) -> None:
    if include is not None:
        raise NotImplementedError('rm(include=...) is not supported on hf://')
    try:
        _FS.rm(uri.as_url(), recursive=True)
    except FileNotFoundError:
        if not ignore_errors:
            raise


@api.touch.register
@fsExceptionHandler
def touch(uri: HfURI) -> None:
    _FS.touch(uri.as_url())


@api._write_binary.register
@fsExceptionHandler
def write_binary(uri: HfURI, data: BinaryIO, compression: bool = False,
                 **kwargs) -> None:
    with _open(uri.as_url(), 'wb', compression) as f:
        shutil.copyfileobj(data, f)


@api.write_text.register
@fsExceptionHandler
def write_text(uri: HfURI, data: str, compression: bool = False,
               encoding: Optional[str] = None) -> None:
    with _open(uri.as_url(), 'w', compression, encoding) as f:
        f.write(data)


@api.write_text_if_absent.register
@fsExceptionHandler
def write_text_if_absent(uri: HfURI, data: str) -> bool:
    if _FS.exists(uri.as_url()):
        return False
    write_text(uri, data)
    return True


@api.atomic_write_text.register
@fsExceptionHandler
def atomic_write_text(uri: HfURI, data: str,
                      compression: bool = False) -> None:
    # Hub commits are atomic: readers never observe partial files.
    write_text(uri, data, compression=compression)


@api.has_write_permission.register
@fsExceptionHandler
def has_write_permission(uri: HfURI) -> bool:
    # The Hub enforces write access at commit time; probe writes would
    # mutate the repo, so report success and let the operation fail loudly.
    return True


@api.get_presigned_helper.register
def get_presigned_helper(uri: HfURI) -> None:
    # The Hub serves files through its own authenticated URLs; the fsutil
    # presigned/multipart contract does not apply.
    return None


@api.customer_facing_path.register
def customer_facing_path(uri: HfURI) -> str:
    return uri.as_url()
