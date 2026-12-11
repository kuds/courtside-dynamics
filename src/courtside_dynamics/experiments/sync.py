"""Local-then-sync: mirror a run directory and seal the mirror.

``TrainConfig.sync_dir`` (default ``None``) splits a run's two homes:
``train()`` writes under ``log_dir`` on local disk and mirrors it to
``sync_dir`` (a Google Drive folder on Colab) at every checkpoint and at
the end. Writing a multi-hour run straight onto the Drive mount is how
evidence got lost (``repo_review_20261016`` R3, critic-4): unflushed
writes when the VM was torn down, a run with no videos and no trace of
why. A mirror is only trusted through its manifest:

- each changed file is streamed into a temporary file beside its
  destination while being hashed, renamed into place, and read back:
  the copy must re-hash to the digest of the bytes that were read;
- files the source no longer has are removed from the mirror -- only
  files this mirror put there;
- only then is the mirror's ``sync_manifest.json`` written, atomically
  and last.

A failure anywhere raises :class:`SyncError` before the new manifest is
written, so the mirror keeps its previous manifest (or none) and
:func:`~courtside_dynamics.experiments.records.verify_run_dir` reports
it incomplete: a changed file no longer matches, and a run record that
never got its terminal copy still says ``"running"``.

The mirror target must be absent or empty when a run starts (checked
before any output by :func:`validate_sync_target`), so every file in it
is this run's. Every pass also refuses, before it writes anything, a
destination holding a file the mirror cannot prove is this run's (one
it did not copy, its manifest for this run id does not list, and that
differs from the source's file): a mistyped destination, such as the
Drive root, is refused instead of having every unrelated file under it
deleted. The run's own mirror target -- the directory its run record
names -- also counts the paths its sealed manifest lists as its own, so
a re-sync finishes a mirror an earlier, failed pass left half-written.

Stable-Baselines3 and torch are never imported here.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from courtside_dynamics.experiments.records import (
    RUN_RECORD_NAME,
    SYNC_MANIFEST_NAME,
    _manifest_entries,
    is_temporary_path,
    manifest_payload,
    read_json_object,
    run_files,
    sha256_file,
    write_json_atomic,
)

_COPY_CHUNK = 1024 * 1024

#: The temporary file :func:`_copy_and_hash` writes beside a destination.
_SYNC_TEMPORARY = ".{name}.sync-tmp"


def _sync_temporary_of(relative: str) -> str:
    """The run-dir-relative temporary file a copy of ``relative`` uses."""
    path = PurePosixPath(relative)
    return path.with_name(_SYNC_TEMPORARY.format(name=path.name)).as_posix()


def _source_run_id(source: Path) -> str:
    """Read the run's recorded ``run_id`` from ``source``, else its basename."""
    for filename in (RUN_RECORD_NAME, SYNC_MANIFEST_NAME):
        path = source / filename
        if not path.is_file():
            continue
        try:
            payload = read_json_object(path, label=filename)
        except ValueError:
            continue
        recorded = payload.get("run_id")
        if isinstance(recorded, str) and recorded:
            return recorded
    return source.name


class SyncError(RuntimeError):
    """A mirror pass failed; the mirror keeps its previous manifest."""


class ManifestMismatchError(SyncError):
    """A mirror pass's copied files differed from ``expected_files``."""


class FinalMirrorError(SyncError):
    """``train()`` sealed its local run directory, but the final mirror failed.

    The local copy (``local_dir``) is the complete run; the mirror
    (``sync_dir``) holds the last checkpoint pass and does not verify
    until ``sync_run_dir(local_dir, sync_dir)`` succeeds. A caller that
    books runs (the campaign notebook) catches this to finish the mirror
    and book the run instead of losing it to a retrain.
    """

    def __init__(
        self,
        message: str,
        *,
        local_dir: str | os.PathLike[str],
        sync_dir: str | os.PathLike[str],
    ) -> None:
        super().__init__(message)
        self.local_dir = Path(local_dir)
        self.sync_dir = Path(sync_dir)


def validate_sync_target(
    log_dir: str | os.PathLike[str], sync_dir: Any
) -> Path | None:
    """Refuse a ``sync_dir`` that cannot hold a clean mirror of ``log_dir``.

    ``None`` passes (no mirror). Otherwise it must be a path that is not
    ``log_dir``, not inside it and not around it; whose parent directory
    exists (an unmounted Drive path fails here instead of filling a
    local folder of the same name); and that is absent or an empty
    directory, so the mirror never mixes with another run's files.
    Returns the resolved path.
    """
    if sync_dir is None:
        return None
    if not isinstance(sync_dir, (str, os.PathLike)) or not str(sync_dir).strip():
        raise TypeError(f"sync_dir must be a non-empty path or None, got {sync_dir!r}")
    target = Path(sync_dir).expanduser().resolve()
    source = Path(log_dir).expanduser().resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError(
            f"sync_dir {target} must be a separate directory from log_dir "
            f"{source} (neither may contain the other)"
        )
    if not target.parent.is_dir():
        raise ValueError(
            f"sync_dir's parent {target.parent} does not exist; on Colab, "
            f"mount Drive first (mount_drive()) -- a missing mount would "
            f"otherwise mirror into a local folder of the same name"
        )
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(
            f"sync_dir {target} already exists and is not an empty "
            f"directory; a mirror must start empty so every file in it is "
            f"this run's. Use a fresh directory"
        )
    return target


def _copy_and_hash(source: Path, destination: Path) -> tuple[int, str]:
    """Stream ``source`` into ``destination``; return what was copied.

    The bytes are hashed as they are read, written to a temporary file
    beside the destination, flushed to the device and renamed into
    place, then read back: a copy whose bytes do not re-hash to what was
    read raises :class:`SyncError`. Files still being written during
    training (TensorBoard events, the monitor CSVs) are mirrored as the
    bytes read here, a consistent snapshot of that moment.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(_SYNC_TEMPORARY.format(name=destination.name))
    digest = hashlib.sha256()
    size = 0
    try:
        with open(source, "rb") as reader, open(temporary, "wb") as writer:
            for chunk in iter(lambda: reader.read(_COPY_CHUNK), b""):
                digest.update(chunk)
                writer.write(chunk)
                size += len(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    expected = digest.hexdigest()
    copied_size = destination.stat().st_size
    copied = sha256_file(destination)
    if copied_size != size or copied != expected:
        raise SyncError(
            f"{destination} does not re-hash to the bytes copied from "
            f"{source} ({copied_size} bytes, sha256 {copied[:12]}; expected "
            f"{size} bytes, {expected[:12]})"
        )
    return size, expected


class RunDirMirror:
    """Mirror one run directory into another and seal the copy.

    Both paths are expanded (``~``) and resolved when the mirror is
    built, so a later change of working directory cannot move it, and
    neither may contain the other. Keeps, per file, the source's (size,
    mtime) at its last verified copy, so a pass re-copies only what
    changed since (``sync(use_cache=False)`` re-copies everything); a
    file whose copy failed is forgotten and re-copied next time.
    :attr:`passes` and :attr:`failures` count :meth:`sync` calls that
    completed and raised.

    A pass only ever overwrites or deletes files it can prove are this
    run's (:meth:`_check_destination`); anything else in the
    destination refuses the pass before it writes.
    """

    def __init__(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        run_id: str | None = None,
    ) -> None:
        self.source = Path(source).expanduser().resolve()
        self.destination = Path(destination).expanduser().resolve()
        if (
            self.source == self.destination
            or self.source in self.destination.parents
            or self.destination in self.source.parents
        ):
            raise ValueError(
                f"cannot mirror {self.source} into {self.destination}: "
                f"neither may contain the other"
            )
        self.run_id = run_id or _source_run_id(self.source)
        self._copied: dict[str, tuple[int, int, int, str]] = {}
        # Every destination path a pass of this mirror wrote, kept even
        # when the change cache forgets it: what a later pass may
        # overwrite or remove.
        self._written: set[str] = set()
        self.passes = 0
        self.failures = 0

    def sync(
        self,
        *,
        use_cache: bool = True,
        expected_files: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """One mirror pass; returns the manifest it wrote.

        Raises :class:`SyncError` (or the underlying ``OSError``) without
        writing a manifest when the destination holds files that are not
        this run's, when any copy, re-hash or cleanup fails, or when
        ``expected_files`` is supplied and does not match the copied
        file table (:class:`ManifestMismatchError`). ``use_cache=False``
        re-copies every file instead of trusting an unchanged
        ``(size, mtime)``.
        """
        try:
            manifest = self._sync(
                use_cache=use_cache, expected_files=expected_files
            )
        except BaseException:
            self.failures += 1
            raise
        self.passes += 1
        return manifest

    def _listed_by_this_run(
        self, *, allow_unreadable: bool = False
    ) -> set[str]:
        """The paths the destination's manifest lists, if it is this run's.

        Raises :class:`SyncError` for a manifest of another run, or for
        one that cannot be read unless ``allow_unreadable`` is ``True``
        (the source's own sealed run record already proves this
        destination is its mirror, so a corrupt FUSE manifest does not
        block re-sync).
        """
        path = self.destination / SYNC_MANIFEST_NAME
        if not path.is_file():
            return set()
        try:
            manifest = read_json_object(path, label=SYNC_MANIFEST_NAME)
            listed = set(_manifest_entries(manifest))
        except ValueError as error:
            if allow_unreadable:
                return set()
            raise SyncError(
                f"{self.destination} holds a {SYNC_MANIFEST_NAME} this mirror "
                f"cannot read ({error}); refusing to overwrite what may be "
                f"another run's mirror. Check the destination path"
            ) from error
        if manifest.get("run_id") != self.run_id:
            raise SyncError(
                f"{self.destination} is the mirror of run "
                f"{manifest.get('run_id')!r}, not {self.run_id!r}; refusing "
                f"to overwrite it. Check the destination path"
            )
        return listed

    def _sealed_paths_if_own_target(self) -> set[str]:
        """The source's sealed paths, when the destination is its own mirror.

        ``train()`` records its mirror target in the run record
        (``sync.dir``) after :func:`validate_sync_target` found it absent
        or empty, so a destination the source's own record names held
        nothing but this run's mirror passes. A pass that failed before
        any manifest was written leaves copies of files that later
        changed, which no manifest lists and a fresh mirror (the manual
        re-sync, the campaign's recovery) did not write; the paths the
        source's sealed ``sync_manifest.json`` lists are claimed for it
        (review 2026-11-27, N3). Empty when the record names another
        directory, or the source has no readable record or seal: a
        mistyped destination is still refused.
        """
        try:
            record = read_json_object(
                self.source / RUN_RECORD_NAME, label=RUN_RECORD_NAME
            )
            sync = record.get("sync")
            target = sync.get("dir") if isinstance(sync, dict) else None
            if not isinstance(target, str) or not target:
                return set()
            if Path(target).expanduser().resolve() != self.destination:
                return set()
            sealed = read_json_object(
                self.source / SYNC_MANIFEST_NAME, label=SYNC_MANIFEST_NAME
            )
            return set(_manifest_entries(sealed))
        except (OSError, ValueError, RuntimeError):
            return set()

    def _check_destination(self, files: list[str]) -> set[str]:
        """Refuse a destination holding files that are not this run's.

        A destination file is this run's when this mirror wrote it, the
        destination's manifest for this run id lists it, it is
        byte-identical to the source's file at the same path (a copy a
        failed pass left before any manifest), or it is a copy's
        temporary leftover for a source file. When the source's own run
        record names the destination as its mirror, the paths its sealed
        manifest lists and any temporary leftover are this run's too
        (:meth:`_sealed_paths_if_own_target`), and an unreadable
        destination manifest does not block recovery (a readable
        manifest naming another run id still refuses). Anything else --
        an unrelated file in a mistyped destination, another run's file
        of the same name, a report written into the mirror after
        training -- would be overwritten or deleted: the pass raises
        :class:`SyncError` before writing anything. Returns the
        destination paths a pass may remove once the source lacks them.
        """
        existing = run_files(self.destination)
        if not existing:
            return set()
        source_files = set(files)
        own_target = self._sealed_paths_if_own_target()
        listed = self._listed_by_this_run(allow_unreadable=bool(own_target))
        temporaries = {_sync_temporary_of(relative) for relative in source_files}
        claimed: set[str] = set()
        foreign = []
        for relative in existing:
            if (
                relative in self._written
                or relative in listed
                or relative in temporaries
                or relative in own_target
                or (own_target and is_temporary_path(relative))
            ):
                claimed.add(relative)
                continue
            source = self.source / relative
            destination = self.destination / relative
            if (
                relative in source_files
                and source.stat().st_size == destination.stat().st_size
                and sha256_file(source) == sha256_file(destination)
            ):
                continue
            foreign.append(relative)
        if foreign:
            raise SyncError(
                f"{self.destination} holds {len(foreign)} file(s) this run's "
                f"mirror did not write and cannot prove are {self.run_id!r}'s "
                f"(e.g. {', '.join(foreign[:5])}); a pass would overwrite or "
                f"delete them, so nothing was written. Check the destination "
                f"path, or move those files out of it"
            )
        return claimed

    def _sync(
        self,
        *,
        use_cache: bool,
        expected_files: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not self.source.is_dir():
            raise SyncError(f"the run directory {self.source} does not exist")
        files = run_files(self.source)
        claimed = (
            self._check_destination(files) if self.destination.is_dir() else set()
        )
        self.destination.mkdir(parents=True, exist_ok=True)
        # Copy run_record.json last (right before writing sync_manifest.json)
        # so an interrupted final pass never lands a terminal run_record.json
        # before the snapshots, models, and summaries it describes.
        ordered = [relative for relative in files if relative != RUN_RECORD_NAME]
        if RUN_RECORD_NAME in files:
            ordered.append(RUN_RECORD_NAME)
        entries: dict[str, tuple[int, str]] = {}
        for relative in ordered:
            source = self.source / relative
            destination = self.destination / relative
            stat = source.stat()
            cached = self._copied.get(relative)
            if (
                use_cache
                and cached is not None
                and cached[:2] == (stat.st_size, stat.st_mtime_ns)
                and destination.is_file()
                and destination.stat().st_size == cached[2]
            ):
                entries[relative] = (cached[2], cached[3])
                continue
            self._copied.pop(relative, None)
            self._written.add(relative)
            size, digest = _copy_and_hash(source, destination)
            self._copied[relative] = (stat.st_size, stat.st_mtime_ns, size, digest)
            entries[relative] = (size, digest)
        # Remove only this run's own files the source no longer has, and
        # copies' temporary leftovers; anything else was refused above.
        keep = set(files)
        for relative in run_files(self.destination):
            if relative not in keep and (
                relative in claimed or relative in self._written
            ):
                (self.destination / relative).unlink()
                self._written.discard(relative)
        payload = manifest_payload(self.run_id, entries)
        if expected_files is not None and payload["files"] != expected_files:
            raise ManifestMismatchError(
                f"the mirror's {SYNC_MANIFEST_NAME} differs from "
                f"{self.source}'s expected file table; manifest not written"
            )
        write_json_atomic(self.destination / SYNC_MANIFEST_NAME, payload)
        return payload


def sync_run_dir(
    source: str | os.PathLike[str], destination: str | os.PathLike[str]
) -> dict[str, Any]:
    """Mirror ``source`` into ``destination`` once (every file re-copied).

    The manual re-sync a failed end-of-run mirror asks for, and the
    notebooks' last step after their post-training cells add plots and
    a replay video to the local run directory. ``destination`` must be
    empty, absent, or this run's own mirror: a pass refuses (raises
    :class:`SyncError` before writing anything) a destination holding
    files it cannot prove are this run's, so a slip in the path -- the
    Drive root, a folder of other runs -- deletes nothing. Returns the
    manifest.
    """
    return RunDirMirror(source, destination).sync()
