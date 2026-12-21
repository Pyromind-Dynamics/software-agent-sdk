import shutil
import stat
import subprocess
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import pytest

from pyromind_common.platform.extract_zip import extract_zip


@pytest.mark.parametrize("name", ["../outside", "/absolute", r"C:\file", r"..\file"])
def test_zip_rejects_unsafe_paths_before_writing(tmp_path, name):
    source = tmp_path / "data.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("ok", b"ok")
        archive.writestr(name, b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(source, tmp_path / "result")
    assert list(tmp_path.iterdir()) == [source]


def test_zip_normalizes_windows_directory_entries(tmp_path):
    source = tmp_path / "data.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("样本\\", b"")
        archive.writestr("样本\\example.txt", b"ok")
    destination = tmp_path / "output"
    assert extract_zip(source, destination)["files"] == 1
    assert (destination / "样本/example.txt").read_bytes() == b"ok"


def test_zip_rejects_links_and_duplicate_destinations(tmp_path):
    source = tmp_path / "data.zip"
    link = ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(source, "w") as archive:
        archive.writestr(link, "../outside")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(source, tmp_path / "result")
    with ZipFile(source, "w") as archive:
        archive.writestr("a/b", b"first")
        archive.writestr(r"a\b", b"second")
    with pytest.raises(ValueError, match="Duplicate"):
        extract_zip(source, tmp_path / "result")


def test_interrupted_zip_resumes_only_verified_files(tmp_path, monkeypatch):
    source = tmp_path / "data.zip"
    destination = tmp_path / "output"
    with ZipFile(source, "w", ZIP_DEFLATED) as archive:
        archive.writestr("a", b"keep")
        archive.writestr("b", b"data")
        archive.writestr("c", b"last")
    copy = shutil.copyfileobj

    def interrupt(src, dst, length):
        if src.name == "b":
            dst.write(b"oops")
            raise InterruptedError
        copy(src, dst, length)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfileobj", interrupt)
        with pytest.raises(InterruptedError):
            extract_zip(source, destination)
    assert not destination.exists()
    partial = next(tmp_path.glob("*.partial"))
    outside = tmp_path / "outside"
    outside.write_bytes(b"untouched")
    (partial / "c").symlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(source, destination)
    assert outside.read_bytes() == b"untouched"
    (partial / "c").unlink()
    result = extract_zip(source, destination)
    assert result["resumed"] == 1
    assert result["files"] == 3
    assert (destination / "b").read_bytes() == b"data"


def test_encrypted_zip_requires_the_supplied_password(tmp_path):
    zip_command = shutil.which("zip")
    if not zip_command:
        pytest.skip("Creating a password-protected fixture requires zip")
    source = tmp_path / "data.zip"
    destination = tmp_path / "result"
    (tmp_path / "sample").write_bytes(b"contents")
    subprocess.run(
        [zip_command, "-q", "-P", "fixture", source, "sample"],
        cwd=tmp_path,
        check=True,
    )
    with pytest.raises(ValueError, match="password"):
        extract_zip(source, destination)
    with pytest.raises((RuntimeError, BadZipFile)):
        extract_zip(source, destination, password=b"incorrect")
    assert not destination.exists()
    assert extract_zip(source, destination, password=b"fixture")["files"] == 1
    assert (destination / "sample").read_bytes() == b"contents"
