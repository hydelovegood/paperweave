from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from paperlab.utils.hashing import sha256_file

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScannedFile:
    path: Path
    filename: str
    sha256: str
    size_bytes: int
    mtime_utc: str


def _validate_discovered_pdf(entry: Path, root: Path) -> Path | None:
    if entry.is_symlink():
        if entry.suffix.lower() == ".pdf":
            log.warning("Skipping symlink during PDF discovery: %s", entry)
        return None

    if entry.suffix.lower() != ".pdf":
        return None

    try:
        resolved_entry = entry.resolve()
    except OSError as exc:
        log.warning("Skipping unreadable path during PDF discovery (%s): %s", exc, entry)
        return None

    if not resolved_entry.is_relative_to(root):
        log.warning("Skipping path escaping target directory during PDF discovery: %s -> %s", entry, resolved_entry)
        return None

    if resolved_entry.suffix.lower() != ".pdf":
        log.warning("Skipping non-PDF resolved path during PDF discovery: %s -> %s", entry, resolved_entry)
        return None

    if not resolved_entry.is_file():
        return None

    return resolved_entry


def discover_pdf_paths(target: Path | str, recursive: bool = False) -> list[Path]:
    resolved = Path(target).expanduser().resolve()

    if resolved.is_file():
        if resolved.suffix.lower() != ".pdf":
            raise ValueError(f"Target file is not a PDF: {resolved}")
        return [resolved]

    if not resolved.is_dir():
        raise FileNotFoundError(f"Target path does not exist: {resolved}")

    discovered: list[Path] = []

    if recursive:
        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            current_dir = Path(dirpath)
            safe_dirnames: list[str] = []
            for dirname in dirnames:
                subdir = current_dir / dirname
                if subdir.is_symlink():
                    log.warning("Skipping symlinked directory during recursive PDF discovery: %s", subdir)
                    continue
                try:
                    resolved_subdir = subdir.resolve()
                except OSError as exc:
                    log.warning("Skipping unreadable directory during recursive PDF discovery (%s): %s", exc, subdir)
                    continue
                if not resolved_subdir.is_relative_to(resolved):
                    log.warning(
                        "Skipping directory escaping target directory during recursive PDF discovery: %s -> %s",
                        subdir,
                        resolved_subdir,
                    )
                    continue
                safe_dirnames.append(dirname)
            dirnames[:] = safe_dirnames

            for filename in filenames:
                validated = _validate_discovered_pdf(current_dir / filename, resolved)
                if validated is not None:
                    discovered.append(validated)
    else:
        for entry in resolved.iterdir():
            validated = _validate_discovered_pdf(entry, resolved)
            if validated is not None:
                discovered.append(validated)

    return sorted(discovered)


def scan_target(
    target: Path | str,
    recursive: bool = False,
    known: dict[str, tuple[int, str, str]] | None = None,
) -> list[ScannedFile]:
    scanned: list[ScannedFile] = []

    for pdf_path in discover_pdf_paths(target, recursive=recursive):
        stat_result = pdf_path.stat()
        mtime_utc = datetime.fromtimestamp(stat_result.st_mtime, timezone.utc).isoformat()
        # Skip re-hashing when the stored record has the same size and mtime.
        stored = known.get(str(pdf_path)) if known else None
        if stored is not None and stored[0] == stat_result.st_size and stored[1] == mtime_utc:
            sha256 = stored[2]
        else:
            sha256 = sha256_file(pdf_path)
        scanned.append(
            ScannedFile(
                path=pdf_path,
                filename=pdf_path.name,
                sha256=sha256,
                size_bytes=stat_result.st_size,
                mtime_utc=mtime_utc,
            )
        )

    return scanned
