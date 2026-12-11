import io
import logging
import os
import shutil
import stat
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from koma.core.archive import ArchiveHandler, cleanup_stale_extract_workspaces
from koma.core.task import TaskCancelled, TaskControl

MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xff"
    b"\xff?\x00\x05\xfe\x02\xfe\xa75\x81\x84\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture
def handler_no_7z(ext_config):
    """强制使用 Python 原生 Zip 的 Handler"""
    with (
        patch("shutil.which", return_value=None),
        patch.object(ArchiveHandler, "_find_7z", return_value=None),
    ):
        return ArchiveHandler(ext_config)


@pytest.fixture
def handler_with_7z(ext_config):
    """强制认为有 7z 的 Handler"""
    with patch.object(ArchiveHandler, "_find_7z", return_value="/usr/bin/7z"):
        return ArchiveHandler(ext_config)


def test_init_detection(ext_config):
    """测试初始化时的 7z 检测逻辑"""
    with patch("shutil.which", return_value="/bin/7z"):
        h = ArchiveHandler(ext_config)
        assert h.seven_zip == "/bin/7z"


@pytest.mark.parametrize(
    "extra_members",
    [
        pytest.param({}, id="single-directory"),
        pytest.param(
            {"__MACOSX/info": b"junk", "Thumbs.db": b"junk"},
            id="with-siblings",
        ),
    ],
)
def test_extract_smart_folder_nested(tmp_path, handler_no_7z, extra_members):
    """仅展开纯单目录；存在同级成员时保留外层及所有成员。"""
    archive_path = tmp_path / "comic.zip"
    temp_root = tmp_path / "temp"
    contents = {"InnerFolder/01.jpg": b"image", **extra_members}

    with zipfile.ZipFile(archive_path, "w") as zf:
        for name, content in contents.items():
            zf.writestr(name, content)

    result = handler_no_7z.extract(archive_path, temp_root)
    result_path = result.root
    image_root = result_path / "InnerFolder" if extra_members else result_path
    assert set(result.members) == set(contents)
    assert result.members["InnerFolder/01.jpg"] == image_root / "01.jpg"
    assert all(path.is_absolute() for path in result.members.values())

    assert result_path.name == ("comic" if extra_members else "InnerFolder")
    assert result_path.is_relative_to(temp_root)
    for name, content in contents.items():
        member = result.members[name]
        assert member.is_relative_to(result_path)
        assert member.read_bytes() == content
    for name in extra_members:
        assert result.members[name] == result_path / name


def test_extract_smart_folder_flat(tmp_path, handler_no_7z):
    """测试智能解压：散乱结构"""
    archive_path = tmp_path / "comic.zip"
    temp_root = tmp_path / "temp"

    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("01.jpg", b"first")
        zf.writestr("02.jpg", b"second")

    result_path = handler_no_7z.extract(archive_path, temp_root).root

    assert result_path.name == "comic"
    assert result_path.is_relative_to(temp_root)
    assert (result_path / "01.jpg").read_bytes() == b"first"


def test_7z_command_generation(tmp_path, handler_with_7z):
    """测试 7z 命令生成是否正确"""
    src = tmp_path / "src"
    src.mkdir()
    out = tmp_path / "out.cbz"

    with patch("subprocess.run") as mock_run:
        handler_with_7z.pack(src, out, fmt="cbz", level="normal")

        args, kwargs = mock_run.call_args
        cmd = args[0]

        assert cmd[0] == "/usr/bin/7z"
        assert "a" in cmd
        assert "-tzip" in cmd  # cbz 对应 zip
        assert "-mx=5" in cmd
        assert kwargs["cwd"] == str(src)


def test_real_zip_pack_preserves_all_files(tmp_path, handler_no_7z, caplog):
    """真实打包保留全部成员并记录原生 ZIP 后端。"""
    src_dir = tmp_path / "source"
    src_dir.mkdir()

    for name, content in {
        "01.jpg": b"image",
        "info.txt": b"info",
        "Thumbs.db": b"database",
        "desktop.ini": b"settings",
        ".ds_store": b"metadata",
    }.items():
        (src_dir / name).write_bytes(content)

    out_cbz = tmp_path / "output.cbz"
    with caplog.at_level(logging.INFO, logger="koma.core.archive"):
        assert handler_no_7z.pack(src_dir, out_cbz, fmt="cbz")
    assert "使用 Python 原生打包: output.cbz (Level: normal)" in caplog.text

    with zipfile.ZipFile(out_cbz) as archive:
        assert set(archive.namelist()) == {
            "01.jpg",
            "info.txt",
            "Thumbs.db",
            "desktop.ini",
            ".ds_store",
        }
        assert archive.read("Thumbs.db") == b"database"


def test_real_zip_extract(tmp_path, handler_no_7z):
    """测试真实解压"""
    zip_path = tmp_path / "test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("folder/a.txt", "content a")
        zf.writestr("b.txt", "content b")

    extract_root = tmp_path / "extract_root"
    result_path = handler_no_7z.extract(zip_path, extract_root).root

    assert result_path.name == "test"
    assert (result_path / "folder" / "a.txt").read_text() == "content a"
    assert (result_path / "b.txt").read_text() == "content b"


def test_extract_cover_native_zip(tmp_path, handler_no_7z):
    """测试原生 zipfile 提取封面，自然排序"""
    zip_path = tmp_path / "test_cover.cbz"

    with zipfile.ZipFile(zip_path, "w") as zf:
        # 故意打乱写入顺序，测试 natsort 是否生效
        zf.writestr("02.png", MINIMAL_PNG)
        zf.writestr("01.png", MINIMAL_PNG)
        zf.writestr("info.txt", b"text data")

    img = handler_no_7z.extract_cover(zip_path)

    assert img is not None
    assert img.size == (1, 1)  # 成功解析出真实的图像属性
    assert img.format in ("PNG", None)
    img.close()


def test_extract_cover_7z_fallback(tmp_path, handler_with_7z):
    """测试 7z 内存提取封面 (针对 rar/7z)"""
    archive_path = tmp_path / "test_cover.rar"
    archive_path.touch()

    # 伪造 7z l -slt (列表信息输出)
    mock_list_res = MagicMock()
    mock_list_res.returncode = 0
    mock_list_res.stdout = "Path = 02.png\nPath = 01.png\nPath = info.txt\n"

    # 伪造 7z e -so (内存流提取)
    mock_ext_res = MagicMock()
    mock_ext_res.returncode = 0
    mock_ext_res.stdout = MINIMAL_PNG

    with patch("subprocess.run", side_effect=[mock_list_res, mock_ext_res]) as mock_run:
        img = handler_with_7z.extract_cover(archive_path)

        assert img is not None
        assert img.size == (1, 1)

        assert mock_run.call_count == 2

        # 验证第一次调用是列出文件
        args_list = mock_run.call_args_list[0][0][0]
        assert "l" in args_list
        assert "-slt" in args_list

        # 验证第二次调用是解压，并且精准抓取了 "01.png"
        args_ext = mock_run.call_args_list[1][0][0]
        assert "e" in args_ext
        assert "-so" in args_ext
        assert "-i!01.png" in args_ext
        assert "-spd" in args_ext
        assert "--" in args_ext
        img.close()


def test_extract_cover_no_images(tmp_path, handler_no_7z, caplog):
    """测试当压缩包内没有合法图片时返回 None"""
    zip_path = tmp_path / "no_images.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("info.txt", b"text data")
        zf.writestr("data.bin", b"binary data")

    img = handler_no_7z.extract_cover(zip_path)
    assert img is None
    assert "归档没有可解码封面" in caplog.text


has_7z = shutil.which("7z") is not None


@pytest.mark.skipif(not has_7z, reason="系统未安装 7z，跳过真实 7z 测试")
def test_real_7z_pack_and_extract(tmp_path, ext_config):
    """真实调用系统 7z 进行打包和解压"""
    handler = ArchiveHandler(ext_config)

    src_dir = tmp_path / "src_7z"
    src_dir.mkdir()
    (src_dir / "cover.jpg").write_bytes(b"data")
    (src_dir / "junk.db").touch()  # 假设这不是垃圾文件

    archive_path = tmp_path / "test.7z"
    success_pack = handler.pack(src_dir, archive_path, fmt="7z")
    assert success_pack is True
    assert archive_path.exists()

    extract_root = tmp_path / "out_7z"
    result_path = handler.extract(archive_path, extract_root).root

    assert result_path.name == "test"
    assert (result_path / "cover.jpg").exists()
    assert (result_path / "cover.jpg").read_bytes() == b"data"


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("01.jpg", True),
        ("folder/01.jpg", True),
        ("folder/sub/01.jpg", True),
        ("../evil.txt", False),
        ("folder/../../evil.txt", False),
        ("/abs.txt", False),
        ("C:/evil.txt", False),
        ("..\\evil.txt", False),
    ],
)
def test_is_safe_member(tmp_path, name, safe):
    """zip-slip 成员名校验：绝对路径 / 上跳 / 盘符都要拒绝"""
    assert ArchiveHandler._is_safe_member(tmp_path.resolve(), name) is safe


def test_extract_rejects_zip_slip(tmp_path, handler_no_7z):
    """含 ../ 越界路径的压缩包必须整体拒绝解压，不能只跳过那一条"""
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../escaped.txt", "pwned")
        zf.writestr("ok.txt", "fine")

    extract_root = tmp_path / "extract_root"

    with pytest.raises(RuntimeError):
        handler_no_7z.extract(zip_path, extract_root)

    # 越界目标不能出现
    assert not (extract_root / "escaped.txt").exists()
    # 整个包被拒绝，正常成员也不应写出
    assert not (extract_root / "evil" / "ok.txt").exists()


def test_extract_rejects_absolute_member(tmp_path, handler_no_7z):
    """绝对路径成员同样必须被拒绝"""
    zip_path = tmp_path / "abs_evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("/abs_escaped.txt", "pwned")
        zf.writestr("ok.txt", "fine")

    extract_root = tmp_path / "extract_root"

    with pytest.raises(RuntimeError):
        handler_no_7z.extract(zip_path, extract_root)

    assert not (extract_root / "abs_evil" / "ok.txt").exists()


def test_extract_normal_zip_still_works(tmp_path, handler_no_7z):
    """回归：加了校验之后，正常的多层目录压缩包仍能解压"""
    zip_path = tmp_path / "normal.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("a/b/c.txt", "deep")
        zf.writestr("top.txt", "top")

    extract_root = tmp_path / "extract_root"
    result_path = handler_no_7z.extract(zip_path, extract_root).root

    assert (result_path / "a" / "b" / "c.txt").read_text() == "deep"
    assert (result_path / "top.txt").read_text() == "top"


@pytest.mark.parametrize("nested", [False, True])
def test_extract_same_name_uses_independent_workspaces(tmp_path, handler_no_7z, nested):
    """同名压缩包和重复提取均不能复用旧容器。"""
    output = tmp_path / "output"
    roots = []
    for index in range(2):
        source = tmp_path / str(index)
        source.mkdir()
        archive = source / "comic.zip"
        name = "pages/01.jpg" if nested else "01.jpg"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(name, str(index))
        roots.append(handler_no_7z.extract(archive, output).root)
    assert roots[0] != roots[1]
    assert all(root.name == ("pages" if nested else "comic") for root in roots)
    assert (roots[0] / "01.jpg").read_text() == "0"
    assert (roots[1] / "01.jpg").read_text() == "1"


def test_extract_does_not_reuse_existing_container_link(tmp_path, handler_no_7z):
    """用户已有的同名链接目录不能成为解压容器。"""
    outside = tmp_path / "existing"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    output = tmp_path / "output"
    output.mkdir()
    try:
        (output / "comic").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境不允许创建目录链接")
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("01.jpg", b"image")
    root = handler_no_7z.extract(archive, output).root
    assert root.name == "comic"
    assert root != output / "comic"
    assert list(outside.iterdir()) == [outside / "keep.txt"]


def test_extract_rejects_linked_output_root(tmp_path, handler_no_7z):
    """工作区自身是链接时应在写入前拒绝。"""
    outside = tmp_path / "existing"
    outside.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境不允许创建目录链接")
    with pytest.raises(RuntimeError, match="链接"):
        handler_no_7z.extract(tmp_path / "comic.zip", linked)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("use_7z", [False, True])
def test_pack_fails_on_directory_enumeration_error(
    tmp_path, handler_no_7z, monkeypatch, use_7z
):
    """读取目录失败不能静默发布一个残缺的归档。"""
    source = tmp_path / "source"
    source.mkdir()
    handler_no_7z.seven_zip = "7z" if use_7z else None

    def denied_walk(self, *, on_error=None):
        assert on_error is not None
        on_error(PermissionError("目录不可读"))
        yield

    monkeypatch.setattr(Path, "walk", denied_walk)
    with patch.object(handler_no_7z, "_run_subprocess") as run:
        assert not handler_no_7z.pack(source, tmp_path / "output.zip")
    run.assert_not_called()


def test_7z_pack_resolves_relative_output(tmp_path, handler_with_7z, monkeypatch):
    """切换到源目录执行 7z 前，输出路径必须先转为绝对路径。"""
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    with patch.object(handler_with_7z, "_run_subprocess", return_value=True) as run:
        assert handler_with_7z.pack(source, Path("output.cbz"), fmt="cbz")
    command = run.call_args.args[0]
    assert command[2] == str(tmp_path / "output.cbz")
    assert run.call_args.kwargs["cwd"] == str(source)


def test_7z_extraction_rejects_link_entries_before_extracting(
    tmp_path, handler_with_7z
):
    """仅使用目录清单模拟链接条目，不构造恶意归档。"""
    listing = b"Path = pages\r\nSymbolic Link = existing\r\n\r\n"
    with (
        patch("subprocess.run", return_value=MagicMock(stdout=listing)),
        patch.object(handler_with_7z, "_run_subprocess") as extract,
        pytest.raises(RuntimeError, match="链接"),
    ):
        handler_with_7z.extract(tmp_path / "comic.7z", tmp_path / "output")
    extract.assert_not_called()
    assert list((tmp_path / "output").iterdir()) == []


def test_extraction_does_not_unwrap_linked_directory(tmp_path, handler_no_7z):
    """模拟后端返回链接目录，必须拒绝而非把链接当内容根目录。"""
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    probe = tmp_path / "probe"
    try:
        probe.symlink_to(existing, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境不允许创建目录链接")
    probe.unlink()

    def extracted_link(archive, container, **kwargs):
        (container / "pages").symlink_to(existing, target_is_directory=True)
        return True

    with (
        patch.object(handler_no_7z, "_extract_zipfile", side_effect=extracted_link),
        pytest.raises(RuntimeError, match="链接"),
    ):
        handler_no_7z.extract(tmp_path / "comic.zip", tmp_path / "output")
    assert (existing / "keep.txt").read_text() == "keep"
    assert list((tmp_path / "output").iterdir()) == []


def test_7z_listing_accepts_windows_member_separators(tmp_path, handler_with_7z):
    """7z 清单在 Windows 使用反斜杠，安全子目录仍应能提取。"""
    listing = b"Path = pages\\01.jpg\r\nAttributes = A\r\n\r\n"
    output = tmp_path / "output"
    output.mkdir()
    with (
        patch("subprocess.run", return_value=MagicMock(stdout=listing)),
        patch.object(handler_with_7z, "_run_subprocess", return_value=True) as extract,
    ):
        assert handler_with_7z._extract_7z(tmp_path / "comic.7z", output)
    assert extract.call_args.args[0][1] == "x"
    assert f"-o{output.resolve()}" in extract.call_args.args[0]


def test_extract_preserves_full_tree_and_original_members(tmp_path, handler_no_7z):
    """禁用去嵌套后，目录成员和外层垃圾都保留精确来源。"""
    archive = tmp_path / "漫画.zip"
    contents = {
        "pages/": b"",
        "pages/空目录/": b"",
        "pages/01.jpg": b"page",
        "__MACOSX/": b"",
        "__MACOSX/info": b"metadata",
        "Thumbs.db": b"database",
    }
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in contents.items():
            zf.writestr(name, data)
    result = handler_no_7z.extract(
        archive, tmp_path / "workspace", unwrap_single_directory=False
    )
    assert result.root.name == "漫画"
    assert set(result.members) == set(contents)
    for name, path in result.members.items():
        assert path == (result.root / name).resolve()
        if name.endswith("/"):
            assert path.is_dir()
        else:
            assert path.read_bytes() == contents[name]


def test_pack_preserves_unselected_members_and_empty_directories(
    tmp_path, handler_no_7z
):
    """归档打包默认保留输入中的所有成员和空目录。"""
    source = tmp_path / "source"
    (source / "__MACOSX" / "empty").mkdir(parents=True)
    (source / "空目录").mkdir()
    (source / "Thumbs.db").write_bytes(b"keep")
    (source / "01.jpg").write_bytes(b"page")
    output = tmp_path / "result.zip"
    assert handler_no_7z.pack(source, output, include_directories=True)
    with zipfile.ZipFile(output) as zf:
        assert set(zf.namelist()) == {
            "__MACOSX/",
            "__MACOSX/empty/",
            "空目录/",
            "Thumbs.db",
            "01.jpg",
        }
        assert zf.read("Thumbs.db") == b"keep"


def test_zip_validates_all_members_before_writing(tmp_path, handler_no_7z):
    """后面的非法成员使整个包在写入第一项前就被拒绝。"""
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("safe.jpg", b"safe")
        zf.writestr("../escape.jpg", b"unsafe")
    with (
        patch.object(zipfile.ZipFile, "extract") as extract,
        pytest.raises(RuntimeError, match="解压失败"),
    ):
        handler_no_7z.extract(archive, tmp_path / "workspace")
    extract.assert_not_called()


def test_extract_cancels_between_zip_members_and_cleans_workspace(
    tmp_path, handler_no_7z
):
    """取消不包装成归档失败，已提取的临时页全部清理。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("01.jpg", b"first")
        zf.writestr("02.jpg", b"second")
    control = TaskControl("extract", lambda event: None)
    real_extract = zipfile.ZipFile.extract
    calls = []

    def cancel_after_first(zf, member, path):
        calls.append(member.filename)
        result = real_extract(zf, member, path)
        control.cancel()
        return result

    workspace = tmp_path / "workspace"
    with (
        patch.object(zipfile.ZipFile, "extract", cancel_after_first),
        pytest.raises(TaskCancelled),
    ):
        handler_no_7z.extract(archive, workspace, control=control)
    assert calls == ["01.jpg"]
    assert list(workspace.iterdir()) == []


def test_pack_cancellation_is_not_converted_to_false(tmp_path, handler_no_7z):
    """目录读取过程中的取消必须透传调用者。"""
    source = tmp_path / "source"
    source.mkdir()
    (source / "01.jpg").write_bytes(b"page")
    control = TaskControl("pack", lambda event: None)
    real_iter = handler_no_7z._iter_files

    def cancel_during_walk(*args, **kwargs):
        control.cancel()
        yield from real_iter(*args, **kwargs)

    with (
        patch.object(handler_no_7z, "_iter_files", side_effect=cancel_during_walk),
        pytest.raises(TaskCancelled),
    ):
        handler_no_7z.pack(source, tmp_path / "result.zip", control=control)


def test_7z_member_mapping_retains_original_separators(tmp_path, handler_with_7z):
    """保留原始成员名，实际路径统一解析到绝对目录。"""
    listing = b"Path = pages\\01.jpg\r\nAttributes = A\r\n\r\n"
    output = tmp_path / "output"
    output.mkdir()
    members = {}
    with (
        patch("subprocess.run", return_value=MagicMock(stdout=listing)),
        patch.object(handler_with_7z, "_run_subprocess", return_value=True),
    ):
        assert handler_with_7z._extract_7z(
            tmp_path / "comic.7z", output, members=members
        )
    assert members == {"pages\\01.jpg": output / "pages" / "01.jpg"}


def test_7z_pack_does_not_add_name_based_exclusions(tmp_path, handler_with_7z):
    """7-Zip 打包不根据文件名添加排除规则。"""
    source = tmp_path / "source"
    (source / "__MACOSX").mkdir(parents=True)
    with patch.object(handler_with_7z, "_run_subprocess", return_value=True) as run:
        assert handler_with_7z.pack(source, tmp_path / "result.7z", fmt="7z")
    assert not any(arg.startswith("-x") for arg in run.call_args.args[0])


def test_7z_cancel_waits_for_extract_command_return(tmp_path, handler_with_7z):
    """外部命令返回后才确认取消并清理解压工作区。"""
    control = TaskControl("extract", lambda event: None)
    completed = []

    def finish_command(command):
        control.cancel()
        completed.append(True)
        return True

    with (
        patch("subprocess.run", return_value=MagicMock(stdout=b"")),
        patch.object(handler_with_7z, "_run_subprocess", side_effect=finish_command),
        pytest.raises(TaskCancelled),
    ):
        handler_with_7z.extract(
            tmp_path / "book.7z", tmp_path / "workspace", control=control
        )
    assert completed == [True]
    assert list((tmp_path / "workspace").iterdir()) == []


def test_cover_extraction_does_not_swallow_cancellation(tmp_path, handler_no_7z):
    """封面读取后收到取消时，不回退到另一个解压引擎。"""
    archive = tmp_path / "book.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("01.png", MINIMAL_PNG)
    control = TaskControl("cover", lambda event: None)

    def cancelled_decode(*args, **kwargs):
        control.cancel()
        raise TaskCancelled("cancelled")

    with (
        patch("koma.core.archive.Image.open", side_effect=cancelled_decode),
        pytest.raises(TaskCancelled),
    ):
        handler_no_7z.extract_cover(archive, control=control)


def test_stale_extract_cleanup_removes_only_old_workspace_directories(tmp_path):
    now = 2_000_000_000.0
    stale = tmp_path / "koma_extract_stale"
    recent = tmp_path / "koma_extract_recent"
    unrelated = tmp_path / "other-session"
    for path in (stale, recent, unrelated):
        path.mkdir()
    os.utime(stale, (now - 31 * 24 * 60 * 60, now - 31 * 24 * 60 * 60))
    os.utime(recent, (now - 60, now - 60))
    os.utime(unrelated, (now - 9 * 24 * 60 * 60, now - 9 * 24 * 60 * 60))

    removed = cleanup_stale_extract_workspaces(now, root=tmp_path)

    assert removed == 1
    assert not stale.exists()
    assert recent.is_dir()
    assert unrelated.is_dir()


def test_extract_result_tracks_workspace(tmp_path, handler_no_7z):
    archive = tmp_path / "book.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("page.jpg", b"page")

    extracted = handler_no_7z.extract(archive, tmp_path / "sessions")

    assert extracted.workspace is not None
    assert extracted.workspace.is_dir()
    assert extracted.root.is_relative_to(extracted.workspace)


def _cover_png(color):
    with Image.new("RGB", (7, 3), color) as image, io.BytesIO() as stream:
        image.save(stream, format="PNG")
        return stream.getvalue()


@pytest.mark.parametrize("backend", ["zip", "7z"])
def test_cover_tries_next_decodable_member_naturally(
    tmp_path, handler_no_7z, handler_with_7z, monkeypatch, caplog, backend
):
    """坏首图不丢整本，且源流关闭后返回图片仍可读；不优先 cover 文件名。"""
    encoded = _cover_png("blue")
    contents = {
        "10.png": _cover_png("blue"),
        "2.png": _cover_png("red"),
        "1.png": encoded[: encoded.index(b"IDAT") + 5],
        "cover.png": _cover_png("green"),
    }
    archive_path = tmp_path / f"book.{backend}"
    if backend == "zip":
        handler = handler_no_7z
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name, payload in contents.items():
                archive.writestr(name, payload)
    else:
        handler = handler_with_7z
        archive_path.touch()

    requested = []
    commands = []

    def run_7z(command, **kwargs):
        commands.append(command)
        if command[1] == "l":
            return MagicMock(
                returncode=0,
                stdout="".join(f"Path = {name}\n" for name in contents),
            )
        member = next(arg[3:] for arg in command if arg.startswith("-i!"))
        requested.append(member)
        return MagicMock(returncode=0, stdout=contents[member])

    streams = []
    original_open = Image.open

    def track_decode(stream, *args, **kwargs):
        streams.append(stream)
        return original_open(stream, *args, **kwargs)

    monkeypatch.setattr("koma.core.archive.subprocess.run", run_7z)
    monkeypatch.setattr("koma.core.archive.Image.open", track_decode)
    with (
        caplog.at_level(logging.WARNING),
        patch.object(zipfile.ZipFile, "extract") as extract,
    ):
        image = handler.extract_cover(archive_path)
    assert image is not None
    with image:
        assert image.size == (7, 3)
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert len(streams) == 2
    assert all(stream.closed for stream in streams)
    extract.assert_not_called()
    assert "1.png" in caplog.text
    assert str(archive_path) in caplog.text
    assert list(tmp_path.iterdir()) == [archive_path]
    if backend == "7z":
        assert requested == ["1.png", "2.png"]
        assert [command[1] for command in commands] == ["l", "e", "e"]
        assert all("-so" in command for command in commands[1:])
    else:
        assert [stream.name for stream in streams] == ["1.png", "2.png"]


@pytest.mark.parametrize("backend", ["zip", "7z"])
def test_all_broken_archive_covers_are_reported(
    tmp_path, handler_no_7z, handler_with_7z, monkeypatch, caplog, backend
):
    archive_path = tmp_path / f"broken.{backend}"
    if backend == "zip":
        handler = handler_no_7z
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("10.png", b"broken ten")
            archive.writestr("2.png", b"broken two")
    else:
        handler = handler_with_7z
        archive_path.touch()
        monkeypatch.setattr(
            "koma.core.archive.subprocess.run",
            MagicMock(
                side_effect=[
                    MagicMock(returncode=0, stdout="Path = 10.png\nPath = 2.png\n"),
                    MagicMock(returncode=0, stdout=b"broken two"),
                    MagicMock(returncode=0, stdout=b"broken ten"),
                ]
            ),
        )
    with caplog.at_level(logging.WARNING):
        assert handler.extract_cover(archive_path) is None
    assert "2.png" in caplog.text
    assert "10.png" in caplog.text
    assert "归档没有可解码封面" in caplog.text
    assert str(archive_path) in caplog.text


@pytest.mark.parametrize("member", ["-cover*.png", "@cover?.png", "pages\\01.png"])
def test_7z_cover_member_is_a_literal_include(tmp_path, handler_with_7z, member):
    """成员即使含开关、列表文件或通配符语法，也只能选择清单中的单个字面名称。"""
    archive_path = tmp_path / "-book.7z"
    archive_path.touch()
    with patch("koma.core.archive.subprocess.run") as run:
        run.side_effect = [
            MagicMock(returncode=0, stdout=f"Path = {member}\n"),
            MagicMock(returncode=0, stdout=_cover_png("red")),
        ]
        image = handler_with_7z.extract_cover(archive_path)
    assert image is not None
    with image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    command = run.call_args.args[0]
    assert f"-i!{member}" in command
    assert "-spd" in command
    assert "-ssc" in command
    assert "-r-" in command
    assert command[command.index("--") + 1 :] == [str(archive_path.resolve())]
    assert member not in command


def test_zip_cover_skips_unsafe_and_link_members(tmp_path, handler_no_7z, caplog):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name in ("../0.png", "/0.png", "C:/0.png", "..\\backslash.png"):
            archive.writestr(name, _cover_png("blue"))
        link = zipfile.ZipInfo("1.png")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(link, _cover_png("blue"))
        archive.writestr("2.png", _cover_png("red"))
    with caplog.at_level(logging.WARNING):
        image = handler_no_7z.extract_cover(archive_path)
    assert image is not None
    with image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert "不安全的封面成员" in caplog.text
    assert list(tmp_path.iterdir()) == [archive_path]


@pytest.mark.parametrize("backend", ["zip", "7z"])
def test_cover_decode_error_during_cancellation_is_propagated(
    tmp_path, handler_no_7z, handler_with_7z, backend
):
    """最后一张图解码失败时的取消也不能变成无封面的成功返回。"""
    archive_path = tmp_path / f"cancelled.{backend}"
    if backend == "zip":
        handler = handler_no_7z
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("1.png", MINIMAL_PNG)
    else:
        handler = handler_with_7z
        archive_path.touch()
    control = TaskControl("cover", lambda event: None)
    streams = []

    def cancel_decode(stream, *args, **kwargs):
        streams.append(stream)
        control.cancel()
        raise OSError("解码中断")

    with (
        patch("koma.core.archive.Image.open", side_effect=cancel_decode),
        patch("koma.core.archive.subprocess.run") as run,
        pytest.raises(TaskCancelled),
    ):
        run.side_effect = [
            MagicMock(returncode=0, stdout="Path = 1.png\nPath = 2.png\n"),
            MagicMock(returncode=0, stdout=MINIMAL_PNG),
        ]
        handler.extract_cover(archive_path, control=control)
    assert len(streams) == 1
    assert streams[0].closed
    assert run.call_count == (0 if backend == "zip" else 2)


def test_7z_cover_command_failure_continues_to_next_member(
    tmp_path, handler_with_7z, caplog
):
    archive_path = tmp_path / "book.7z"
    archive_path.touch()
    with patch("koma.core.archive.subprocess.run") as run:
        run.side_effect = [
            MagicMock(returncode=0, stdout="Path = 1.png\nPath = 2.png\n"),
            MagicMock(returncode=2, stdout=b""),
            MagicMock(returncode=0, stdout=_cover_png("red")),
        ]
        image = handler_with_7z.extract_cover(archive_path)
    assert image is not None
    with image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert "1.png" in caplog.text
    assert run.call_count == 3


@pytest.mark.parametrize("backend", ["zip", "7z"])
def test_cover_cancellation_closes_already_detached_image(
    tmp_path, handler_no_7z, handler_with_7z, backend
):
    archive_path = tmp_path / f"cancelled_copy.{backend}"
    payload = _cover_png("red")
    if backend == "zip":
        handler = handler_no_7z
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("1.png", payload)
            archive.writestr("2.png", payload)
    else:
        handler = handler_with_7z
        archive_path.touch()
    control = TaskControl("cover", lambda event: None)
    original_copy = Image.Image.copy
    copies = []

    def cancel_after_copy(source, *args, **kwargs):
        image = original_copy(source, *args, **kwargs)
        copies.append(image)
        control.cancel()
        return image

    with (
        patch.object(Image.Image, "copy", cancel_after_copy),
        patch("koma.core.archive.subprocess.run") as run,
        pytest.raises(TaskCancelled),
    ):
        run.side_effect = [
            MagicMock(returncode=0, stdout="Path = 1.png\nPath = 2.png\n"),
            MagicMock(returncode=0, stdout=payload),
        ]
        handler.extract_cover(archive_path, control=control)
    assert len(copies) == 1
    with pytest.raises(ValueError):
        copies[0].getpixel((0, 0))
    assert run.call_count == (0 if backend == "zip" else 2)


def test_7z_cover_skips_unsafe_member_paths(tmp_path, handler_with_7z, caplog):
    archive_path = tmp_path / "unsafe.7z"
    archive_path.touch()
    with patch("koma.core.archive.subprocess.run") as run:
        run.side_effect = [
            MagicMock(
                returncode=0,
                stdout="Path = ../0.png\nPath = /0.png\nPath = C:/0.png\nPath = 2.png\n",
            ),
            MagicMock(returncode=0, stdout=_cover_png("red")),
        ]
        image = handler_with_7z.extract_cover(archive_path)
    assert image is not None
    with image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert run.call_count == 2
    assert "-i!2.png" in run.call_args.args[0]
    assert "不安全的封面成员" in caplog.text
    assert list(tmp_path.iterdir()) == [archive_path]
