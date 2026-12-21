"""Extract a dataset ZIP on mounted storage without a system unzip command."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import time
import zlib
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile, ZipFile, ZipInfo

from filelock import FileLock, Timeout


_CHUNK = 1024 * 1024


def _directory(info: ZipInfo) -> bool:
    return info.orig_filename.endswith(("/", "\\"))


def _members(archive: ZipFile) -> dict[Path, ZipInfo]:
    members: dict[Path, ZipInfo] = {}
    for info in archive.infolist():
        name = info.orig_filename.replace("\\", "/")
        path = Path(name)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if (
            not path.parts
            or "\x00" in name
            or PureWindowsPath(name).anchor
            or ".." in path.parts
            or kind not in (0, stat.S_IFREG, stat.S_IFDIR)
            or (_directory(info) and info.file_size != 0)
        ):
            raise ValueError(f"Unsafe ZIP member: {name!r}")
        if path in members:
            raise ValueError(f"Duplicate ZIP path: {name!r}")
        members[path] = info
    return members


def _matches(path: Path, info: ZipInfo) -> bool:
    if path.stat().st_size != info.file_size:
        return False
    checksum = 0
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK):
            checksum = zlib.crc32(chunk, checksum)
    return checksum == info.CRC


def _resume(staging: Path, members: dict[Path, ZipInfo]) -> set[Path]:
    verified: set[Path] = set()
    directories = {parent for path in members for parent in path.parents}
    directories.update(path for path, info in members.items() if _directory(info))
    for path in staging.rglob("*"):
        relative = path.relative_to(staging)
        if path.is_symlink():
            raise ValueError("Unsafe link in partial ZIP output")
        if relative in directories and path.is_dir():
            continue
        if (
            relative not in members
            or not path.is_file()
            or _directory(members[relative])
        ):
            raise ValueError("Unexpected file in partial ZIP output")
        if _matches(path, members[relative]):
            verified.add(relative)
        else:
            path.unlink()
    return verified


def _unpack(
    archive: ZipFile,
    staging: Path,
    members: dict[Path, ZipInfo],
    password: bytes | None,
) -> int:
    verified = _resume(staging, members)
    remaining = sum(
        info.file_size for path, info in members.items() if path not in verified
    )
    if remaining > shutil.disk_usage(staging).free:
        raise OSError(f"Insufficient space for {remaining} remaining bytes")
    count = len(verified)
    last = time.monotonic()
    for relative, info in members.items():
        if relative in verified:
            continue
        target = staging / relative
        if _directory(info):
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info, pwd=password) as src, target.open("xb") as dst:
            # Reading to EOF verifies the ZIP CRC.
            shutil.copyfileobj(src, dst, _CHUNK)
            if dst.tell() != info.file_size:
                raise BadZipFile("Incomplete ZIP member")
        count += 1
        if time.monotonic() - last >= 15:
            print(f"Extracted {count} files", file=sys.stderr, flush=True)
            last = time.monotonic()
    return len(verified)


def extract_zip(
    source: Path, destination: Path, *, password: bytes | None = None
) -> dict[str, int | str]:
    """Publish a complete directory, retaining interrupted work for the next call."""
    with ZipFile(source) as archive:
        members = _members(archive)
        files = [info for info in members.values() if not _directory(info)]
        if any(info.compress_type == 99 for info in files):
            raise ValueError("Unsupported AES ZIP. Request an unencrypted ZIP.")
        if not password and any(info.flag_bits & 1 for info in files):
            raise ValueError("Encrypted ZIP requires --password-file or a plain ZIP.")
        identity = hashlib.sha256()
        for info in members.values():
            identity.update(f"{info.filename}\0{info.file_size}:{info.CRC}\0".encode())
        staging = destination.with_name(
            f".{destination.name}.{identity.hexdigest()[:16]}.partial"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock = destination.with_name(f".{destination.name}.zip.lock")
        with FileLock(str(lock), timeout=0):
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Destination already exists: {destination}")
            if staging.is_symlink():
                raise ValueError("Unsafe partial ZIP directory")
            staging.mkdir(mode=0o700, exist_ok=True)
            resumed = _unpack(archive, staging, members, password)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Destination already exists: {destination}")
            staging.rename(destination)
    return {
        "status": "completed",
        "destination": str(destination),
        "files": len(files),
        "bytes": sum(info.file_size for info in files),
        "resumed": resumed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--password-file", type=Path)
    args = parser.parse_args()
    try:
        password = (
            args.password_file.read_bytes().rstrip(b"\r\n")
            if args.password_file
            else None
        )
        result = extract_zip(args.archive, args.destination, password=password)
    except Timeout:
        parser.exit(1, "Another ZIP extraction is using this destination.\n")
    except (BadZipFile, OSError, RuntimeError, ValueError, zlib.error) as error:
        parser.exit(1, f"ZIP extraction failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
