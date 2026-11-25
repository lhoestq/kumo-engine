# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for fsutil ``hf://`` (Hugging Face Hub) support.

URI tests need huggingface_hub installed but no network. Read tests access
the public Hub and skip when huggingface_hub is missing or huggingface.co is
unreachable. Write tests are skipped unless ``HF_TEST_WRITE_URI`` names a
writable Hub or Bucket location, e.g.::

    HF_TEST_WRITE_URI=hf://datasets/<user>/<scratch-repo> \
        pytest test/io_utils/fsutil/local/test_hf.py
"""
import os
import uuid

import pytest

from io_utils import fsutil
from io_utils.fsutil.uri import HfURI, ParseURI

REPO = 'hf://datasets/uoft-cs/cifar10'
SHARD = f'{REPO}/plain_text/test-00000-of-00001.parquet'
MODEL_FILE = 'hf://sentence-transformers/all-MiniLM-L6-v2/config.json'
WRITE_URI = os.getenv('HF_TEST_WRITE_URI')


def _hub_reachable() -> bool:
    try:
        from huggingface_hub import HfFileSystem
        return HfFileSystem().exists('datasets/uoft-cs/cifar10/README.md')
    except Exception:
        return False


@pytest.fixture(scope='module')
def hub_available():
    if not _hub_reachable():
        pytest.skip('huggingface.co unreachable or hub not installed')


def test_hf_uri_repo_types():
    uri = ParseURI('hf://datasets/ns/name/some/file.parquet')
    assert uri.repo_type == 'datasets' and uri.repo_id == 'ns/name'
    assert uri.path == 'some/file.parquet'
    assert uri.filename() == 'some/file.parquet'
    assert ParseURI('hf://spaces/user/app').repo_type == 'spaces'
    bucket = ParseURI('hf://buckets/lhoestq/my-bucket/logs/run1/')
    assert bucket.repo_id == 'lhoestq/my-bucket'
    assert bucket.dir_path() == 'logs/run1/'
    # Unprefixed repo ids are models, like huggingface_hub.HfFileSystem.
    assert ParseURI('hf://ns/name').repo_type == 'models'
    # as_url() renders huggingface_hub's canonical form.
    assert ParseURI('hf://ns/name').as_url() == 'hf://models/ns/name'


def test_hf_uri_revision_and_roundtrip():
    uri = ParseURI('hf://datasets/ns/name@refs%2Fpr%2F1/data/x.parquet')
    assert uri.revision == 'refs/pr/1'
    assert uri.as_url() == 'hf://datasets/ns/name@refs/pr/1/data/x.parquet'
    assert ParseURI(uri.as_url()) == uri
    assert ParseURI('hf://datasets/ns/name').dir_path() == ''
    assert ParseURI('hf://datasets/ns/name/data').dir_path() == 'data/'
    # Grammar details are decided by huggingface_hub, not by us.
    parsed = ParseURI('hf://ns/name@rev@rev2/file')
    assert parsed.revision == 'rev@rev2' and parsed.path == 'file'


def test_hf_uri_invalid():
    for bad in ('hf://', 'hf://solo'):
        with pytest.raises(ValueError):
            ParseURI(bad)
    with pytest.raises(ValueError):
        HfURI(repo_id='ns/name', repo_type='tables')


class TestHfReads:
    """Reads against the public cifar10 dataset (no writes, no auth)."""

    def test_exists_isdir_filesize(self, hub_available):
        assert fsutil.exists(REPO)
        assert fsutil.isdir(REPO)
        assert fsutil.isdir(f'{REPO}/plain_text')
        assert fsutil.exists(SHARD)
        assert not fsutil.isdir(SHARD)
        assert fsutil.filesize(SHARD) == 23940850
        assert fsutil.filesize(REPO) is None
        assert fsutil.filesize(f'{REPO}/does/not/exist') is None
        assert not fsutil.exists(
            'hf://datasets/this-org-does-not-exist-xyz/repo')

    def test_listdir(self, hub_available):
        names = {entry.removeprefix(REPO + '/')
                 for entry in fsutil.listdir(REPO)}
        assert names == {'.gitattributes', 'README.md', 'plain_text'}
        detailed = fsutil.listdir(f'{REPO}/plain_text', detail=True)
        assert all(not entry.is_directory for entry in detailed)
        assert fsutil.contains_subdir(REPO)
        assert not fsutil.contains_subdir(f'{REPO}/plain_text')
        assert fsutil.dirsize(f'{REPO}/plain_text') == 23940850 + 119705255

    def test_reads(self, hub_available):
        readme = fsutil.read_text(f'{REPO}/README.md')
        assert 'cifar' in readme.lower()
        assert readme == fsutil.read_binary(f'{REPO}/README.md').decode()
        payloads = fsutil.get_many_if_present(
            [f'{REPO}/README.md', f'{REPO}/nope.md'])
        assert payloads[0] == readme.encode()
        assert payloads[1] is None
        with fsutil.get_binary_handle(SHARD, 'r') as handle:
            assert handle.read(4) == b'PAR1'
        with fsutil.get_handle(f'{REPO}/README.md', 'r') as handle:
            assert 'cifar' in handle.read().lower()

    def test_object_identity_and_version(self, hub_available):
        identity = fsutil.object_identity(f'{REPO}/README.md')
        assert identity.size == 5157 and identity.version
        # git-backed repos expose no per-file timestamps.
        assert fsutil.get_last_modified_time(
            f'{REPO}/README.md') == -1.0

    def test_model_repo(self, hub_available):
        # Unprefixed repo ids reach model repos, canonicalised to
        # 'hf://models/...' on the way to HfFileSystem.
        assert fsutil.exists(MODEL_FILE)
        assert '"model_type"' in fsutil.read_text(MODEL_FILE)

    def test_pyarrow_filesystem(self, hub_available):
        # fsutil bridges HfFileSystem for PyArrow (PyFileSystem over
        # FSSpecHandler), so hf:// reads like any other cloud path: paired
        # with the scheme-free path form PyArrow expects.
        import pyarrow.dataset as pads
        directory = f'{REPO}/plain_text'
        filesystem = fsutil.pyarrow_filesystem(directory)
        dataset = pads.dataset(ParseURI(directory).fsspec_path(),
                               filesystem=filesystem, format='parquet')
        assert dataset.count_rows() == 60000
        assert sorted(f.path.rsplit('/', 1)[-1]
                      for f in dataset.get_fragments()) == [
            'test-00000-of-00001.parquet', 'train-00000-of-00001.parquet']

    def test_copy_file_to_local(self, hub_available, tmp_path):
        fsutil.copy_file(f'{REPO}/README.md', str(tmp_path))
        assert (tmp_path / 'README.md').read_text().lower().count('cifar')


@pytest.mark.skipif(not WRITE_URI,
                    reason='HF_TEST_WRITE_URI is not set')
class TestHfWrites:
    """Round-trips against a scratch repo/bucket given by HF_TEST_WRITE_URI
    (requires write credentials; skipped by default)."""

    def _uri(self, *parts):
        return '/'.join((WRITE_URI.rstrip('/'), *parts))

    def test_write_roundtrip(self, tmp_path):
        run = self._uri(f'fsutil-test-{uuid.uuid4().hex[:8]}')
        file_uri = self._uri(os.path.basename(run), 'data.txt')
        try:
            assert not fsutil.exists(file_uri)
            fsutil.write_text(file_uri, 'hello hf')
            assert fsutil.read_text(file_uri) == 'hello hf'
            assert fsutil.exists(file_uri) and fsutil.isdir(run)
            assert fsutil.filesize(file_uri) == len('hello hf')
            assert fsutil.write_text_if_absent(file_uri, 'other') is False
            fsutil.atomic_write_text(file_uri, 'hello hf')
            assert fsutil.object_identity(file_uri).size == len('hello hf')
            with fsutil.get_binary_handle(file_uri, 'r') as handle:
                assert handle.read() == b'hello hf'
            assert f'{os.path.basename(run)}' in [
                name.rsplit('/', 1)[-1] for name in fsutil.listdir(
                    self._uri())]
            # hf -> local (file lands inside the directory) ...
            fsutil.copy_file(file_uri, str(tmp_path))
            assert (tmp_path / 'data.txt').read_text() == 'hello hf'
            # ... and local -> hf.
            uploaded = self._uri(os.path.basename(run), 'uploaded.txt')
            fsutil.copy_file(str(tmp_path / 'data.txt'), uploaded)
            assert fsutil.read_text(uploaded) == 'hello hf'
            fsutil.write_binary(uploaded, b'bytes win')
            assert fsutil.read_text(uploaded, compression=False,
                                    encoding='latin-1') == 'bytes win'
        finally:
            if fsutil.exists(run):
                fsutil.rm(run)
            assert not fsutil.exists(run)

    def test_pyarrow_roundtrip(self):
        # PyArrow reads and writes through the bridged filesystem, paired
        # with the scheme-free path form (see HfURI.fsspec_path).
        import pyarrow as pa
        import pyarrow.parquet as pq
        run = self._uri(f'fsutil-arrow-{uuid.uuid4().hex[:8]}')
        target = f'{run}/part-0.parquet'
        filesystem = fsutil.pyarrow_filesystem(target)
        path = ParseURI(target).fsspec_path()
        try:
            pq.write_table(pa.table({'a': [1, 2, 3]}), path,
                           filesystem=filesystem)
            assert pq.read_table(path, filesystem=filesystem).num_rows == 3
        finally:
            if fsutil.exists(run):
                fsutil.rm(run)
