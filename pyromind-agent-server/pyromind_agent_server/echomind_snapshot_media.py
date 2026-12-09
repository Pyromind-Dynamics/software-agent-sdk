from typing import TypedDict


class SnapshotMediaFile(TypedDict):
    path: str
    sha256: str
    size: int


MAX_SNAPSHOT_MEDIA_BYTES = 64 * 1024 * 1024

SNAPSHOT_MEDIA_WORKER = """
import hashlib
import json
import os
import stat
import sys
import uuid
from pathlib import Path, PurePosixPath

root = Path(sys.argv[1]).resolve(strict=True)
request = json.loads(sys.argv[2])
limit = int(sys.argv[3])
flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
root_fd = os.open(root, flags | os.O_DIRECTORY)
root_device = os.fstat(root_fd).st_dev


def parts(path):
    parsed = PurePosixPath(path)
    if not parsed.is_absolute() or '..' in parsed.parts or str(parsed) != path:
        raise ValueError('invalid_path')
    return parsed.parts[1:]


def directory(path, create=False):
    current = os.dup(root_fd)
    try:
        for name in parts(path):
            if create:
                try:
                    os.mkdir(name, 0o755, dir_fd=current)
                except FileExistsError:
                    pass
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=current)
            os.close(current)
            current = child
            if os.fstat(current).st_dev != root_device:
                raise ValueError('outside_mount')
        return current
    except BaseException:
        os.close(current)
        raise


def regular(parent, name):
    descriptor = os.open(name, flags, dir_fd=parent)
    info = os.fstat(descriptor)
    if (not stat.S_ISREG(info.st_mode) or info.st_dev != root_device
            or not 0 < info.st_size <= limit):
        os.close(descriptor)
        raise ValueError('invalid_media')
    return descriptor


def digest(descriptor, target=None):
    before = os.fstat(descriptor)
    checksum = hashlib.sha256()
    size = 0
    while chunk := os.read(descriptor, 1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise ValueError('oversized_media')
        checksum.update(chunk)
        if target is not None:
            target.write(chunk)
    after = os.fstat(descriptor)
    if (size != before.st_size or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns):
        raise ValueError('changed_media')
    return {'sha256': checksum.hexdigest(), 'size': size}


def verify(parent, name, expected):
    descriptor = regular(parent, name)
    try:
        if digest(descriptor) != expected:
            raise ValueError('checksum_mismatch')
    finally:
        os.close(descriptor)


def copy(source, destination):
    entry = PurePosixPath(source)
    parent = directory(str(entry.parent))
    try:
        descriptor = regular(parent, entry.name)
    finally:
        os.close(parent)
    temporary = '.snapshot-' + uuid.uuid4().hex
    staged = None
    try:
        staged = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o600, dir_fd=destination)
        with os.fdopen(staged, 'wb') as output:
            staged = None
            result = digest(descriptor, output)
            output.flush()
            os.fchmod(output.fileno(), 0o644)
            os.fsync(output.fileno())
        name = result['sha256'] + entry.suffix.lower()
        try:
            os.link(temporary, name, src_dir_fd=destination,
                    dst_dir_fd=destination, follow_symlinks=False)
        except FileExistsError:
            verify(destination, name, result)
        return name, result
    finally:
        os.close(descriptor)
        if staged is not None:
            os.close(staged)
        try:
            os.unlink(temporary, dir_fd=destination)
        except FileNotFoundError:
            pass


try:
    results = {}
    if request['operation'] == 'copy':
        target = directory(request['directory'], create=True)
        try:
            for source in request['files']:
                name, result = copy(source, target)
                results[source] = {
                    'path': request['directory'].rstrip('/') + '/' + name, **result,
                }
        finally:
            os.close(target)
    elif request['operation'] == 'verify':
        for item in request['files']:
            entry = PurePosixPath(item['path'])
            parent = directory(str(entry.parent))
            try:
                verify(parent, entry.name, {
                    'sha256': item['sha256'], 'size': item['size'],
                })
            finally:
                os.close(parent)
    else:
        raise ValueError('invalid_operation')
    print(json.dumps({'ok': True, 'files': results}))
except (OSError, ValueError, KeyError, TypeError):
    print(json.dumps({'ok': False, 'error': 'snapshot_media_invalid'}))
finally:
    os.close(root_fd)
"""
