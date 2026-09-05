# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``extract_blobs`` must survive whatever a directory sweep walks into.

The contract this module pins is narrow and load-bearing: one awkward entry in
a directory costs that entry and nothing else.  Every case below used to cost
the whole sweep -- a hang, an uncaught ``OSError``, or a descriptor leak that
made some later, innocent file fail instead.
"""

from __future__ import annotations

import os
import signal
import stat
from pathlib import Path

import pytest

from gpu_extract import extract_blobs

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cubins"


def test_a_fifo_does_not_hang_the_sweep(tmp_path: Path) -> None:
    """``open("rb").read()`` on a FIFO blocks until someone writes to it.

    Nobody ever does, so a sweep that met one stopped there.  Named with a
    ``.cubin`` suffix so an extractor would have claimed it.
    """
    if not hasattr(os, "mkfifo"):
        pytest.skip("no mkfifo on this platform")
    fifo = tmp_path / "pipe.cubin"
    os.mkfifo(fifo)

    def _timeout(signum: int, frame: object) -> None:
        raise TimeoutError("extract_blobs blocked on a FIFO")

    previous = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(5)
    try:
        assert list(extract_blobs(fifo)) == []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_a_broken_symlink_is_skipped_not_raised(tmp_path: Path) -> None:
    """``OSError`` is not an ``ExtractError``, so it escaped the per-plugin
    handler and ended the caller's loop.
    """
    link = tmp_path / "broken.cubin"
    link.symlink_to(tmp_path / "does_not_exist")
    assert list(extract_blobs(link)) == []


def test_a_directory_is_skipped_not_raised(tmp_path: Path) -> None:
    target = tmp_path / "looks_like_a_file.cubin"
    target.mkdir()
    assert list(extract_blobs(target)) == []


def test_a_symlink_to_a_real_file_still_works(tmp_path: Path) -> None:
    """The regular-file check follows symlinks; refusing them would be a
    regression of its own, since ``fixtures/`` and most install trees are full
    of them.
    """
    source = FIXTURES / "saxpy_cuda13_sm80.cubin"
    if not source.exists():
        pytest.skip(f"missing committed fixture: {source}")
    link = tmp_path / "linked.cubin"
    link.symlink_to(source)
    blobs = list(extract_blobs(link))
    assert len(blobs) == 1
    assert blobs[0].target_arch == "sm_80"


def test_repeated_extraction_does_not_leak_descriptors(tmp_path: Path) -> None:
    """The head read was ``path.open("rb").read(n)`` with no close.

    A sweep of a few thousand files ran the process out of handles, and the
    failure surfaced on whatever file happened to come after the limit rather
    than on anything actually wrong with it.
    """
    source = FIXTURES / "saxpy_cuda13_sm80.cubin"
    if not source.exists():
        pytest.skip(f"missing committed fixture: {source}")
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("no /proc/self/fd on this platform")

    list(extract_blobs(source))  # warm any lazy imports
    before = len(os.listdir(fd_dir))
    for _ in range(300):
        list(extract_blobs(source))
    after = len(os.listdir(fd_dir))
    assert after <= before + 2, f"descriptors grew from {before} to {after} over 300 extractions"


def test_an_unreadable_file_is_skipped_not_raised(tmp_path: Path) -> None:
    target = tmp_path / "denied.cubin"
    target.write_bytes(b"\x7fELF" + b"\x00" * 128)
    target.chmod(0)
    if os.access(target, os.R_OK):  # running as root: the mode is not enforced
        pytest.skip("cannot make a file unreadable as this user")
    try:
        assert list(extract_blobs(target)) == []
    finally:
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)


# ---------------------------------------------------------------------------
# extract() must apply the same evidence test detect() does
# ---------------------------------------------------------------------------


def test_nvgi_magic_alone_does_not_make_a_vbios(tmp_path: Path) -> None:
    """``detect()`` corroborates the magic with a second field, but only over
    the 1 KiB head it is handed.  A magic past that head reached ``extract()``
    unexamined and the whole file came back as a VBIOS.
    """
    path = tmp_path / "fake.rom"
    path.write_bytes(b"NVGI" + b"\x00" * 4096)
    assert list(extract_blobs(path)) == []


def test_a_text_file_behind_an_engine_magic_is_not_an_engine(tmp_path: Path) -> None:
    """The header parser scrapes ``sm_`` tokens, so prose that mentions an
    architecture became the engine's reported target.
    """
    path = tmp_path / "notes.engine"
    path.write_bytes(b"\x7fTRT" + b"These release notes describe sm_90 support.\n" * 300)
    assert list(extract_blobs(path)) == []
