from pathlib import Path, PureWindowsPath

import pytest

from koma.core import file_safety
from koma.core.file_safety import (
    atomic_output,
    available_directory,
    move_no_replace,
    output_directory,
    output_name,
    probe_directory_publication,
    publish_staged_contents,
    validate_prefix,
)


def test_atomic_output_replaces_only_after_complete_write(tmp_path: Path):
    target = tmp_path / "result.zip"
    target.write_bytes(b"old")

    with pytest.raises(RuntimeError), atomic_output(target) as staged:
        assert staged.suffix == ".zip"
        staged.write_bytes(b"partial")
        raise RuntimeError("encoding failed")

    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]

    with atomic_output(target) as staged:
        staged.write_bytes(b"complete")
    assert target.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [target]


def test_move_no_replace_preserves_existing_target_and_source(tmp_path: Path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"source")
    target.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        move_no_replace(source, target)

    assert source.read_bytes() == b"source"
    assert target.read_bytes() == b"existing"


def test_move_no_replace_publishes_source_without_overwrite(tmp_path: Path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"data")

    move_no_replace(source, target)

    assert not source.exists()
    assert target.read_bytes() == b"data"


@pytest.mark.parametrize(
    "prefix", ["../", "..\\", "/absolute", "C:\\outside", "bad:name"]
)
def test_validate_prefix_rejects_path_components(prefix: str):
    with pytest.raises(ValueError):
        validate_prefix(prefix)


@pytest.mark.parametrize(
    ("name", "input_name", "expected"),
    [
        ("  中文 工作流  ", "输入 空格", "(工作流-中文 工作流) 输入 空格"),
        (' ../分组\\页:<>"|?* ', "漫画", "(工作流-.._分组_页_______) 漫画"),
        ("页\x00\x1f\x7f\x85\x9f尾", "漫画", "(工作流-页_____尾) 漫画"),
        ("整理", "../分组\\页:尾.", "(工作流-整理) .._分组_页_尾"),
        ("整理", "", "(工作流-整理)"),
        ("整理", "..", "(工作流-整理)"),
    ],
)
def test_output_name_is_one_safe_directory(tmp_path, name, input_name, expected):
    result = output_name(f"工作流-{name.strip()}", input_name)
    assert result == expected
    assert PureWindowsPath(result).name == result
    assert (tmp_path / result).parent == tmp_path


@pytest.mark.parametrize(
    ("kind", "source_kind", "unique"),
    [
        ("转换", "directory", False),
        ("工作流-整理", "file", True),
        ("合集", "missing", True),
    ],
)
def test_output_directory_uses_type_input_and_unoccupied_sibling(
    tmp_path, kind, source_kind, unique
):
    source = tmp_path / ("漫画.v2.zip" if source_kind == "file" else "漫画.v2")
    if source_kind == "directory":
        source.mkdir()
    elif source_kind == "file":
        source.write_bytes(b"archive")
    base = tmp_path / f"({kind}) 漫画.v2"
    base.mkdir()
    retained = base / "readme.txt"
    retained.write_bytes(b"previous output")
    second = base.with_name(f"{base.name} (2)")
    second.write_bytes(b"existing file")
    before = set(tmp_path.iterdir())

    target = output_directory(kind, source, unique=unique)

    assert target == (base.with_name(f"{base.name} (3)") if unique else base)
    assert set(tmp_path.iterdir()) == before
    assert retained.read_bytes() == b"previous output"
    assert second.read_bytes() == b"existing file"


@pytest.mark.parametrize("create", [False, True])
def test_available_directory_preserves_occupied_names_and_reserves_exclusively(
    tmp_path, create
):
    base = tmp_path / "输出"
    base.mkdir()
    (base / "page.webp").write_bytes(b"previous output")
    second = base.with_name("输出 (2)")
    second.write_bytes(b"not a directory")
    base.with_name("输出 (3)").mkdir()
    before = set(tmp_path.iterdir())

    target = available_directory(base, create=create)

    assert target == base.with_name("输出 (4)")
    if create:
        assert target.is_dir() and not list(target.iterdir())
        assert available_directory(base, create=True) == base.with_name("输出 (5)")
    else:
        assert not target.exists()
        assert set(tmp_path.iterdir()) == before
    assert (base / "page.webp").read_bytes() == b"previous output"
    assert second.read_bytes() == b"not a directory"


def test_available_directory_propagates_invalid_parent_without_creating_output(
    tmp_path,
):
    parent = tmp_path / "existing-file"
    parent.write_bytes(b"retained")
    with pytest.raises(OSError):
        available_directory(parent / "output", create=True)
    assert parent.read_bytes() == b"retained"
    assert set(tmp_path.iterdir()) == {parent}


def test_publish_collision_restores_files_and_directories(tmp_path):
    staged = tmp_path / "暂存"
    (staged / "2").mkdir(parents=True)
    (staged / "1.png").write_bytes(b"page")
    (staged / "2/3.png").write_bytes(b"nested")
    (staged / "10.png").write_bytes(b"new")
    (tmp_path / "10.png").write_bytes(b"user")

    with pytest.raises(FileExistsError):
        publish_staged_contents(staged, tmp_path, check_owned=lambda: None)

    assert {p.name for p in tmp_path.iterdir()} == {"暂存", "10.png"}
    assert (tmp_path / "10.png").read_bytes() == b"user"
    assert (staged / "1.png").read_bytes() == b"page"
    assert (staged / "2/3.png").read_bytes() == b"nested"
    assert (staged / "10.png").read_bytes() == b"new"


def test_directory_publication_probe_accepts_windows_existing_target_denial(
    tmp_path, monkeypatch
):
    publish = file_safety.publish_directory_no_replace
    calls = 0

    def deny_existing_target(source, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert source.is_dir() and target.is_dir()
            raise PermissionError("Windows denies renaming over an empty directory")
        publish(source, target)

    monkeypatch.setattr(
        file_safety, "publish_directory_no_replace", deny_existing_target
    )

    probe_directory_publication(tmp_path)

    assert calls == 2
