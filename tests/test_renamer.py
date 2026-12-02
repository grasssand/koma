import csv
import os
import shutil
import stat
import tempfile
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from koma.core.file_safety import move_no_replace
from koma.core.renamer import KOMA_TMP_PREFIX, RenameBatchError, Renamer
from koma.core.report import HEADER
from koma.core.results import ConversionResult, Status
from koma.core.scanner import ScanResult
from koma.core.task import PathChange, TaskCancelled, TaskControl


@pytest.fixture
def renamer_setup(tmp_path):
    work_dir = tmp_path / "chapter_1"
    work_dir.mkdir()
    (work_dir / "10.avif").touch()
    (work_dir / "cover.webp").touch()
    (work_dir / "2.png").touch()
    (work_dir / "001.jpg").touch()
    return work_dir


def test_renamer_success(renamer_setup, ext_config, mock_image_processor):
    """测试常规重命名逻辑"""
    work_dir = renamer_setup

    with patch("koma.core.renamer.Scanner") as MockScanner:
        res = ScanResult()
        res.to_convert = [work_dir / "10.avif", work_dir / "cover.webp"]
        res.to_copy = [work_dir / "2.png", work_dir / "001.jpg"]

        mock_instance = MockScanner.return_value
        mock_instance.run.return_value = iter([(work_dir, res)])

        renamer = Renamer(work_dir, ext_config, mock_image_processor)
        renamer.run({"prefix": "test_", "start_index": 5})

        # 验证封面置顶 + 自然排序
        assert (work_dir / "test_005.webp").exists()  # cover
        assert (work_dir / "test_006.jpg").exists()  # 001
        assert (work_dir / "test_007.png").exists()  # 2
        assert (work_dir / "test_008.avif").exists()  # 10


@pytest.mark.parametrize("export_csv", [False, True])
def test_renamer_skip_single_cover(
    tmp_path, ext_config, mock_image_processor, export_csv
):
    """测试仅含单张 Cover 图时跳过"""
    work_dir = tmp_path / "cover_only"
    work_dir.mkdir()
    cover_file = work_dir / "cover.jpg"
    cover_file.write_bytes(b"cover bytes")

    with patch("koma.core.renamer.Scanner") as MockScanner:
        res = ScanResult()
        res.to_copy = [cover_file]

        mock_instance = MockScanner.return_value
        mock_instance.run.return_value = iter([(work_dir, res)])

        renamer = Renamer(work_dir, ext_config, mock_image_processor)
        result = renamer.run({"export_csv": export_csv})

        # 验证未被重命名
        assert cover_file.exists()
        assert not (work_dir / "000.jpg").exists()
        assert result.rows == []
        assert result.path_changes == []
        if export_csv:
            with result.report_paths[0].open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                assert list(csv.reader(stream)) == [
                    list(HEADER),
                    [
                        str(cover_file),
                        str(cover_file),
                        "0.01",
                        "0.01",
                        "100.00%",
                        Status.SKIPPED.value,
                        "",
                    ],
                ]
        else:
            assert result.report_paths == []


def test_renamer_csv_export(renamer_setup, ext_config, mock_image_processor):
    """测试 CSV 导出"""
    work_dir = renamer_setup
    source = work_dir / "10.avif"
    content = b"non-empty image"
    source.write_bytes(content)
    with patch("koma.core.renamer.Scanner") as MockScanner:
        res = ScanResult()
        res.to_convert = [work_dir / "10.avif"]

        mock_instance = MockScanner.return_value
        mock_instance.run.return_value = iter([(work_dir, res)])

        renamer = Renamer(work_dir, ext_config, mock_image_processor)
        result = renamer.run(options={"export_csv": True})

        csv_files = list(work_dir.glob("rename_report_*.csv"))
        assert len(csv_files) == 1

        with open(csv_files[0], encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert (
            rows[0]
            == list(HEADER)
            == [
                "源文件",
                "新文件",
                "原大小(KB)",
                "新大小(KB)",
                "比例%",
                "状态",
                "错误",
            ]
        )
        assert rows[1:] == [
            [
                str(source.absolute()),
                str((work_dir / "000.avif").absolute()),
                f"{len(content) / 1024:.2f}",
                f"{len(content) / 1024:.2f}",
                "100.00%",
                Status.SUCCEEDED.value,
                "",
            ]
        ]
        assert csv_files[0].read_bytes().startswith(b"\xef\xbb\xbf")
        assert result.rows == [[str(work_dir), "10.avif", "000.avif"]]


@pytest.mark.parametrize("suffix", [".zip", ".ZIP", ".cbz"])
def test_renamer_archive_processing(tmp_path, ext_config, mock_image_processor, suffix):
    """新包默认输出 ZIP，回收旧包保持原路径，相邻其他格式的包不受影响。"""
    archive_file = tmp_path / f"漫画 原名{suffix}"
    target = (
        archive_file if suffix.lower() == ".zip" else archive_file.with_suffix(".zip")
    )
    with zipfile.ZipFile(archive_file, "w") as zf:
        zf.writestr("p1.png", b"first")
        zf.writestr("p2.jpg", b"second")
    original = archive_file.read_bytes()
    neighbor = tmp_path / "漫画 原名.7z"
    neighbor.write_bytes(b"existing")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    changes = []

    def recycle(path):
        backup = Path(path)
        assert backup == archive_file
        assert backup.read_bytes() == original
        backup.unlink()

    with patch("koma.core.cleanup.send2trash", side_effect=recycle) as trash:
        rows = renamer._process_archive(archive_file, path_changes=changes)

    assert len(rows) == 2
    assert neighbor.read_bytes() == b"existing"
    assert changes == [PathChange(archive_file, target)]
    with zipfile.ZipFile(target) as zf:
        assert zf.read("000.png") == b"first"
        assert zf.read("001.jpg") == b"second"
    trash.assert_called_once()
    assert {path.name for path in tmp_path.iterdir()} == {
        target.name,
        neighbor.name,
    }


def test_rename_rollback_on_failure(tmp_path, ext_config, mock_image_processor):
    """
    测试阶段 2 中途失败时能完整回滚：
    文件名与内容都必须恢复原状，且不能残留 koma_tmp_* 文件。
    """
    work_dir = tmp_path / "rollback"
    work_dir.mkdir()
    targets = [work_dir / "10.jpg", work_dir / "20.jpg", work_dir / "30.jpg"]
    for i, p in enumerate(targets):
        p.write_bytes(f"content-{i}".encode())

    call_count = 0

    def flaky_move(source, target):
        """前 3 次暂存正常，第 5 次发布失败。"""
        nonlocal call_count
        call_count += 1
        if call_count == 5:
            raise OSError("模拟文件被占用")
        move_no_replace(source, target)

    renamer = Renamer(work_dir, ext_config, mock_image_processor)
    report_results = []

    with (
        patch("koma.core.renamer.move_no_replace", side_effect=flaky_move),
        pytest.raises(RenameBatchError) as error,
    ):
        renamer._rename_files_in_dir(
            work_dir, targets, return_csv=True, report_results=report_results
        )

    assert error.value.rows == []
    assert report_results == [
        ConversionResult(
            source,
            len(f"content-{i}"),
            len(f"content-{i}"),
            Status.FAILED,
            "模拟文件被占用",
            source,
        )
        for i, source in enumerate(targets)
    ]

    # 原始文件名与内容都完好
    for i, p in enumerate(targets):
        assert p.exists(), f"{p.name} 未被还原"
        assert p.read_bytes() == f"content-{i}".encode()

    # 没有留下中间态文件
    assert list(work_dir.glob(f"{KOMA_TMP_PREFIX}*")) == []
    assert not (work_dir / "000.jpg").exists()


def test_cleanup_junk_classification_uses_image_extension(
    ext_config, mock_image_processor, tmp_path
):
    from koma.core.scanner import Scanner

    work_dir = tmp_path / "junk_check"
    work_dir.mkdir()
    hidden_image = work_dir / ".tmp_abc.jpg"
    regular_image = work_dir / f"{KOMA_TMP_PREFIX}abc.jpg"
    hidden_image.touch()
    regular_image.touch()
    scanner = Scanner(work_dir, ext_config, mock_image_processor)

    assert not scanner._is_junk(hidden_image, clean_non_images=True)
    assert not scanner._is_junk(regular_image, clean_non_images=True)


def test_archive_original_kept_when_move_fails(
    tmp_path, ext_config, mock_image_processor
):
    """新包无法发布时，原包与映射报告都不能被提前提交。"""
    archive_file = tmp_path / "test.zip"
    with zipfile.ZipFile(archive_file, "w") as zf:
        zf.writestr("p1.jpg", b"original")
    original = archive_file.read_bytes()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None

    def fail_publication(source, target):
        if source.parent.name.startswith(".koma-clean-stage-"):
            assert source.parent.parent == archive_file.parent
            raise OSError("磁盘已满")
        move_no_replace(source, target)

    result = ScanResult()
    result.archives = [archive_file]
    with (
        patch("koma.core.renamer.Scanner") as scanner,
        patch(
            "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
        ) as trash,
        patch("koma.core.cleanup.move_no_replace", side_effect=fail_publication),
        patch.object(renamer, "_write_csv_report") as report,
    ):
        scanner.return_value.run.return_value = iter([(tmp_path, result)])
        with pytest.raises(RenameBatchError) as error:
            renamer.run(
                {
                    "include_archives": True,
                    "export_csv": True,
                }
            )

    assert error.value.rows == []
    report.assert_not_called()
    trash.assert_called_once_with(str(archive_file))
    assert archive_file.read_bytes() == original
    assert list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*")) == []
    assert not (tmp_path / "test.cbz").exists()


@pytest.mark.parametrize(
    "options", [{"prefix": "../"}, {"start_index": -1}, {"pack_format": "rar"}]
)
def test_invalid_options_fail_before_scanning(
    tmp_path, ext_config, mock_image_processor, options
):
    """非法前缀或序号必须在扫描前拒绝。"""
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with patch("koma.core.renamer.Scanner") as scanner, pytest.raises(ValueError):
        renamer.run(options)
    scanner.assert_not_called()


@pytest.mark.parametrize("start_index", [-1, True, False, 1.5, "0", None])
def test_invalid_start_index_fails_before_scanning_or_renaming(
    tmp_path, ext_config, mock_image_processor, start_index
):
    """非整数、布尔值和负数必须在扫描或改名之前拒绝。"""
    source = tmp_path / "page.jpg"
    source.write_bytes(b"original")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with (
        patch("koma.core.renamer.Scanner") as scanner,
        pytest.raises(ValueError, match="起始序号"),
    ):
        renamer.run({"start_index": start_index})
    scanner.assert_not_called()
    with pytest.raises(ValueError, match="起始序号"):
        renamer._rename_files_in_dir(tmp_path, [source], start_index=start_index)
    assert source.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [source]


def test_rename_collision_preserves_unselected_file(
    tmp_path, ext_config, mock_image_processor
):
    """POSIX rename 会覆盖目标；核心逻辑必须明确禁止这种替换。"""
    source = tmp_path / "page.jpg"
    source.write_bytes(b"page")
    target = tmp_path / "000.jpg"
    target.write_bytes(b"user")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with pytest.raises(FileExistsError):
        renamer._rename_files_in_dir(tmp_path, [source], True)
    assert source.read_bytes() == b"page"
    assert target.read_bytes() == b"user"
    assert list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*")) == []


def test_nested_rename_rollback_uses_full_original_paths(
    tmp_path, ext_config, mock_image_processor
):
    """嵌套目录出现同名文件时，也必须各自回到原目录。"""
    sources = []
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        source = folder / "page.jpg"
        source.write_text(name)
        sources.append(source)
    calls = 0

    def fail_second_publication(source, target):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("无法发布")
        move_no_replace(source, target)

    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with (
        patch("koma.core.renamer.move_no_replace", side_effect=fail_second_publication),
        pytest.raises(RenameBatchError) as error,
    ):
        renamer._rename_files_in_dir(tmp_path, sources, True)
    assert error.value.rows == []
    for source in sources:
        assert source.read_text() == source.parent.name
    assert not (tmp_path / "page.jpg").exists()
    assert not list(tmp_path.rglob(f"{KOMA_TMP_PREFIX}*"))


def test_rollback_does_not_replace_new_user_file(
    tmp_path, ext_config, mock_image_processor
):
    """回滚时原位置被其他文件占用，保留用户文件与暂存中的原数据。"""
    first = tmp_path / "a.jpg"
    second = tmp_path / "b.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    calls = 0

    def collide_during_publication(source, target):
        nonlocal calls
        calls += 1
        if calls == 4:
            first.write_bytes(b"new user data")
            raise OSError("发布失败")
        move_no_replace(source, target)

    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    report_results = []
    with (
        patch(
            "koma.core.renamer.move_no_replace", side_effect=collide_during_publication
        ),
        pytest.raises(RenameBatchError) as error,
    ):
        renamer._rename_files_in_dir(
            tmp_path, [first, second], True, report_results=report_results
        )
    assert first.read_bytes() == b"new user data"
    assert second.read_bytes() == b"second"
    retained = list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*"))
    assert len(retained) == 1
    assert retained[0].read_bytes() == b"first"
    assert error.value.rows == [[str(tmp_path), str(first), str(retained[0])]]
    assert error.value.path_changes == [PathChange(first, retained[0])]
    assert [result.file for result in report_results] == [first, second]
    assert [result.output_path for result in report_results] == [retained[0], second]
    assert all(result.status == Status.FAILED for result in report_results)
    assert "回滚未完成" in report_results[0].error
    report = renamer._write_csv_report(report_results)
    with report.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows == [
        list(HEADER),
        [
            str(first),
            str(retained[0]),
            "0.00",
            "0.00",
            "100.00%",
            Status.FAILED.value,
            report_results[0].error,
        ],
        [
            str(second),
            str(second),
            "0.01",
            "0.01",
            "100.00%",
            Status.FAILED.value,
            "发布失败",
        ],
    ]


def test_batch_failure_preserves_successful_report_rows(
    tmp_path, ext_config, mock_image_processor
):
    """后续目录失败不能丢掉已成功目录的映射，也不能汇报整批成功。"""
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    (good / "page.jpg").write_bytes(b"good")
    (bad / "page.jpg").write_bytes(b"bad")
    (bad / "000.jpg").write_bytes(b"keep")
    good_result = ScanResult()
    good_result.to_copy = [good / "page.jpg"]
    bad_result = ScanResult()
    bad_result.to_copy = [bad / "page.jpg"]
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with patch("koma.core.renamer.Scanner") as scanner:
        scanner.return_value.run.return_value = iter(
            [(good, good_result), (bad, bad_result)]
        )
        with pytest.raises(RenameBatchError) as error:
            renamer.run({"export_csv": True})
    assert error.value.rows == [[str(good), "page.jpg", "000.jpg"]]
    assert (good / "000.jpg").read_bytes() == b"good"
    reports = list(tmp_path.glob("rename_report_*.csv"))
    assert len(reports) == 1
    with reports[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            list(HEADER),
            [
                str(good / "page.jpg"),
                str(good / "000.jpg"),
                "0.00",
                "0.00",
                "100.00%",
                Status.SUCCEEDED.value,
                "",
            ],
        ]


def test_archive_publication_race_preserves_original_and_competing_file(
    tmp_path, ext_config, mock_image_processor
):
    """原路径被抢占时不覆盖其他文件，原包保留在可恢复目录。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("page.jpg", b"image")
    original = archive.read_bytes()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)

    def race(source, target):
        if source.parent.name.startswith(".koma-clean-stage-"):
            target.write_bytes(b"other user")
        move_no_replace(source, target)

    with (
        patch("koma.core.cleanup.move_no_replace", side_effect=race),
        patch(
            "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
        ) as trash,
        pytest.raises(RuntimeError, match="原件保留在"),
    ):
        renamer._process_archive(archive)
    assert archive.read_bytes() == b"other user"
    backups = list(tmp_path.glob(".koma-original-*/comic.zip"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    trash.assert_called_once_with(str(archive))


@pytest.mark.parametrize("member", ["000.jpg", "cover.jpg", "pages/000.jpg"])
def test_archive_noop_does_not_repack_or_trash(
    tmp_path, ext_config, mock_image_processor, member
):
    """已正确编号的归档保持原样。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(member, b"image")
    original = archive.read_bytes()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    report_results = []
    with (
        patch.object(renamer.archive_handler, "pack") as pack,
        patch("koma.core.cleanup.send2trash") as trash,
    ):
        assert renamer._process_archive(archive, report_results=report_results) == []
    pack.assert_not_called()
    trash.assert_not_called()
    assert archive.read_bytes() == original
    logical_path = f"{archive}!/{member}"
    assert report_results == [
        ConversionResult(logical_path, 5, 5, Status.SKIPPED, output_path=logical_path)
    ]


def test_trash_failure_restores_original_archive_and_does_not_commit_rows(
    tmp_path, ext_config, mock_image_processor
):
    """回收失败时恢复原名和原字节，不报告未提交的新包映射。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("page.jpg", b"image")
    original = archive.read_bytes()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    changes = []
    report_results = []
    with (
        patch("koma.core.cleanup.send2trash", side_effect=OSError("回收站不可用")),
        pytest.raises(OSError, match="回收站不可用"),
    ):
        renamer._process_archive(
            archive, path_changes=changes, report_results=report_results
        )
    assert changes == []
    assert report_results == []
    assert archive.read_bytes() == original
    assert list(tmp_path.iterdir()) == [archive]


def test_run_returns_exact_paths_and_separate_reports(
    tmp_path, ext_config, mock_image_processor
):
    """映射直接来自事务，报告不进入漫画目录。"""
    root = tmp_path / "漫画"
    root.mkdir()
    source = root / "旧名.jpg"
    source.write_bytes(b"page")
    reports = tmp_path / "reports" / "rename"
    renamer = Renamer(root, ext_config, mock_image_processor)
    result = renamer.run({"export_csv": True}, report_dir=reports)

    assert result.path_changes == [PathChange(source, root / "000.jpg")]
    assert result.rows == [[str(root), "旧名.jpg", "000.jpg"]]
    assert len(result.report_paths) == 1
    assert result.report_paths[0].parent == reports
    assert result.report_paths[0].is_file()
    assert not list(root.glob("*.csv"))


def test_report_failure_retains_committed_mapping(
    tmp_path, ext_config, mock_image_processor
):
    """报告失败不能掩盖已经提交的文件位置。"""
    source = tmp_path / "page.jpg"
    source.write_bytes(b"page")
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"not a directory")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with pytest.raises(RenameBatchError) as error:
        renamer.run({"export_csv": True}, report_dir=blocked)

    assert error.value.path_changes == [PathChange(source, tmp_path / "000.jpg")]
    assert error.value.report_paths == []
    assert str(blocked) in str(error.value)
    assert (tmp_path / "000.jpg").read_bytes() == b"page"


def test_cancel_before_run_does_not_scan(tmp_path, ext_config, mock_image_processor):
    """已取消的任务不能触发扫描或改名。"""
    control = TaskControl("rename", lambda event: None)
    control.cancel()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with patch("koma.core.renamer.Scanner") as scanner, pytest.raises(TaskCancelled):
        renamer.run(control=control)
    scanner.assert_not_called()


def test_cancel_during_two_phase_rename_finishes_transaction(
    tmp_path, ext_config, mock_image_processor
):
    """取消在两阶段事务结束后生效，并保留已提交映射。"""
    sources = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for source in sources:
        source.write_bytes(source.name.encode())
    control = TaskControl("rename", lambda event: None)

    def progress(current, total, message):
        if current == 1 and "重命名:" in message:
            control.cancel()

    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with pytest.raises(TaskCancelled):
        renamer.run({"export_csv": True}, progress, control=control)

    assert not list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*"))
    assert (tmp_path / "000.jpg").read_bytes() == b"a.jpg"
    assert (tmp_path / "001.jpg").read_bytes() == b"b.jpg"
    assert control.results[-1].path_changes == (
        PathChange(sources[0], tmp_path / "000.jpg"),
        PathChange(sources[1], tmp_path / "001.jpg"),
    )
    assert len(control.results[-1].report_paths) == 1
    with (
        control.results[-1]
        .report_paths[0]
        .open(encoding="utf-8-sig", newline="") as stream
    ):
        assert list(csv.reader(stream)) == [
            list(HEADER),
            *[
                [
                    str(source),
                    str(tmp_path / f"{index:03d}.jpg"),
                    "0.00",
                    "0.00",
                    "100.00%",
                    Status.SUCCEEDED.value,
                    "",
                ]
                for index, source in enumerate(sources)
            ],
        ]


def test_archive_preserves_unselected_members_and_tracks_publication(
    tmp_path, ext_config, mock_image_processor
):
    """重命名归档图片时保留其他成员并保持原目录结构。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pages/page.jpg", b"page")
        zf.writestr("Thumbs.db", b"thumbs")
        zf.writestr("__MACOSX/meta", b"metadata")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    changes = []
    with patch(
        "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
    ):
        renamer._process_archive(
            archive, preserve_archive_structure=True, path_changes=changes
        )

    published = archive
    assert changes == [PathChange(archive, published)]
    with zipfile.ZipFile(published) as zf:
        assert zf.read("pages/000.jpg") == b"page"
        assert zf.read("Thumbs.db") == b"thumbs"
        assert zf.read("__MACOSX/meta") == b"metadata"


def test_archive_cancel_after_publication_preserves_committed_result(
    tmp_path, ext_config, mock_image_processor
):
    """回收后的晚到取消不撤销已发布新包，旧包从原路径进入回收站。"""
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("page.jpg", b"page")
    original = archive.read_bytes()
    control = TaskControl("rename", lambda event: None)
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)

    def publish_and_cancel(source, target):
        move_no_replace(source, target)
        if source.parent.name.startswith(".koma-clean-stage-"):
            control.cancel()

    with (
        patch("koma.core.cleanup.move_no_replace", side_effect=publish_and_cancel),
        patch(
            "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
        ) as trash,
        pytest.raises(TaskCancelled),
    ):
        renamer.run({"include_archives": True, "export_csv": True}, control=control)
    trash.assert_called_once_with(str(archive))
    assert control.results[-1].path_changes == (PathChange(archive, archive),)
    assert archive.read_bytes() != original
    with zipfile.ZipFile(archive) as renamed:
        assert renamed.read("000.jpg") == b"page"
    reports = control.results[-1].report_paths
    assert len(reports) == 1
    assert set(tmp_path.iterdir()) == {archive, reports[0]}
    with reports[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            list(HEADER),
            [
                f"{archive}!/page.jpg",
                f"{archive}!/000.jpg",
                "0.00",
                "0.00",
                "100.00%",
                Status.SUCCEEDED.value,
                "",
            ],
        ]


@pytest.mark.parametrize("publish_fails", [False, True])
def test_owned_readonly_archive_replacement_never_changes_real_source(
    tmp_path, ext_config, mock_image_processor, monkeypatch, publish_fails
):
    """copy2 的只读位不能阻止工作包替换；发布失败仍保留原字节及属性。"""
    source = tmp_path / "真实源.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("2.png", b"two")
        archive.writestr("10.png", b"ten")
    source_bytes = source.read_bytes()
    source_mode = stat.S_IMODE(source.stat().st_mode)
    source.chmod(source_mode & ~stat.S_IWUSR)
    readonly_mode = stat.S_IMODE(source.stat().st_mode)
    owned = tmp_path / "独占副本"
    owned.mkdir()
    working = owned / "book.zip"
    shutil.copy2(source, working)
    renamer = Renamer(owned, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    replace_file = os.replace
    attempted = []
    changes = []

    def windows_replace(staged, target):
        assert target == working
        assert not working.samefile(source)
        if not target.stat().st_mode & stat.S_IWUSR:
            raise PermissionError(5, "只读目标拒绝替换")
        attempted.append(target)
        if publish_fails:
            raise PermissionError(5, "注入发布失败")
        return replace_file(staged, target)

    monkeypatch.setattr("koma.core.renamer.os.replace", windows_replace)
    try:
        if publish_fails:
            with pytest.raises(PermissionError, match="注入发布失败"):
                renamer._process_archive(
                    working, owned_root=owned, path_changes=changes
                )
            assert changes == []
            assert working.read_bytes() == source_bytes
            assert stat.S_IMODE(working.stat().st_mode) == readonly_mode
        else:
            renamer._process_archive(working, owned_root=owned, path_changes=changes)
            assert changes == [PathChange(working, working)]
            with zipfile.ZipFile(working) as archive:
                assert archive.read("000.png") == b"two"
                assert archive.read("001.png") == b"ten"
        assert attempted == [working]
        assert source.read_bytes() == source_bytes
        assert stat.S_IMODE(source.stat().st_mode) == readonly_mode
        assert not list(owned.glob(f"{KOMA_TMP_PREFIX}*"))
    finally:
        source.chmod(source_mode)
        working.chmod(source_mode)


def test_owned_readonly_hardlink_is_rejected_before_changing_source_attributes(
    tmp_path, ext_config, mock_image_processor
):
    """独占参数不是硬链接授权，不能通过工作包改写真实源的只读属性。"""
    source = tmp_path / "真实源.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("2.png", b"two")
        archive.writestr("10.png", b"ten")
    source_bytes = source.read_bytes()
    mode = stat.S_IMODE(source.stat().st_mode)
    owned = tmp_path / "独占副本"
    owned.mkdir()
    working = owned / "book.zip"
    try:
        working.hardlink_to(source)
    except OSError:
        pytest.skip("当前文件系统不支持硬链接")
    source.chmod(mode & ~stat.S_IWUSR)
    readonly_mode = stat.S_IMODE(source.stat().st_mode)
    renamer = Renamer(owned, ext_config, mock_image_processor)
    try:
        with pytest.raises(ValueError, match="硬链接"):
            renamer._process_archive(working, owned_root=owned)
        assert source.read_bytes() == source_bytes
        assert working.samefile(source)
        assert stat.S_IMODE(source.stat().st_mode) == readonly_mode
    finally:
        source.chmod(mode)


def test_unsupported_archive_format_keeps_original_untouched(
    tmp_path, ext_config, mock_image_processor
):
    """不支持的输出格式在解包前拒绝，不改动原件。"""
    archive = tmp_path / "漫画.zip"
    archive.write_bytes(b"original archive")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with (
        patch.object(renamer.archive_handler, "extract") as extract,
        pytest.raises(ValueError, match="保留原包"),
    ):
        renamer._process_archive(archive, pack_format="rar")
    extract.assert_not_called()
    assert archive.read_bytes() == b"original archive"


def test_owned_archive_format_is_controlled_by_output_node(
    tmp_path, ext_config, mock_image_processor
):
    """工作流中间节点不能隐式变更归档格式。"""
    archive = tmp_path / "comic.zip"
    archive.write_bytes(b"original archive")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    with pytest.raises(ValueError, match="输出节点"):
        renamer._process_archive(archive, pack_format="cbz", owned_root=tmp_path)
    assert archive.read_bytes() == b"original archive"


@pytest.mark.parametrize("outcome", ["released", "locked", "changed", "cancelled"])
def test_owned_archive_windows_lock_rechecks_target_and_preserves_recovery(
    tmp_path, ext_config, mock_image_processor, monkeypatch, outcome
):
    owned = tmp_path / "独占副本"
    owned.mkdir()
    working = owned / "工作包.zip"
    with zipfile.ZipFile(working, "w") as archive:
        archive.writestr("2.png", b"two")
        archive.writestr("10.png", b"ten")
    original = working.read_bytes()
    renamer = Renamer(owned, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    control = TaskControl("rename", lambda event: None)
    replace_file = os.replace
    attempts = []
    waits = []
    changes = []

    def locked_replace(staged, target):
        attempts.append(Path(staged))
        if outcome == "released" and len(attempts) > 1:
            return replace_file(staged, target)
        error = PermissionError(13, "拒绝访问")
        error.winerror = 5
        raise error

    def wait(delay):
        waits.append(delay)
        if outcome == "changed":
            working.write_bytes(b"external replacement")
        elif outcome == "cancelled":
            control.cancel()
            control.checkpoint()

    monkeypatch.setattr("koma.core.renamer.os.replace", locked_replace)
    monkeypatch.setattr(control, "wait_retry", wait)
    if outcome == "released":
        renamer._process_archive(
            working, owned_root=owned, control=control, path_changes=changes
        )
        assert changes == [PathChange(working, working)]
        assert len(attempts) == 2
        with zipfile.ZipFile(working) as archive:
            assert archive.read("000.png") == b"two"
            assert archive.read("001.png") == b"ten"
    else:
        expected = TaskCancelled if outcome == "cancelled" else RuntimeError
        with pytest.raises(expected) as failure:
            renamer._process_archive(
                working, owned_root=owned, control=control, path_changes=changes
            )
        assert changes == []
        assert working.read_bytes() == (
            b"external replacement" if outcome == "changed" else original
        )
        if outcome == "locked":
            assert len(attempts) == 5
            assert waits == [0.2, 0.4, 0.8, 1.6]
            assert str(attempts[-1]) in str(failure.value)
            with zipfile.ZipFile(attempts[-1]) as archive:
                assert archive.read("000.png") == b"two"
                assert archive.read("001.png") == b"ten"
    if outcome != "locked":
        assert not list(owned.glob(f"{KOMA_TMP_PREFIX}*"))


@pytest.mark.skipif(os.name != "nt", reason="真实 Windows 共享删除句柄")
@pytest.mark.parametrize("release_lock", [False, True])
def test_owned_archive_replacement_with_real_windows_file_handle(
    tmp_path, ext_config, mock_image_processor, monkeypatch, release_lock
):
    import ctypes
    from ctypes import wintypes

    working = tmp_path / "工作包.zip"
    with zipfile.ZipFile(working, "w") as archive:
        archive.writestr("2.png", b"two")
    original = working.read_bytes()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = create(str(working), 0x80000000, 3, None, 3, 0, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    control = TaskControl("rename", lambda event: None)
    waits = []

    def wait(delay):
        nonlocal handle
        waits.append(delay)
        if release_lock and handle is not None:
            kernel.CloseHandle(handle)
            handle = None

    monkeypatch.setattr(control, "wait_retry", wait)
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    try:
        if release_lock:
            renamer._process_archive(working, owned_root=tmp_path, control=control)
            with zipfile.ZipFile(working) as archive:
                assert archive.read("000.png") == b"two"
            assert waits == [0.2]
        else:
            with pytest.raises(RuntimeError, match="新包保留在"):
                renamer._process_archive(working, owned_root=tmp_path, control=control)
            assert working.read_bytes() == original
            staged = list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*/工作包.zip"))
            assert len(staged) == 1
            with zipfile.ZipFile(staged[0]) as archive:
                assert archive.read("000.png") == b"two"
    finally:
        if handle is not None:
            kernel.CloseHandle(handle)


@pytest.mark.parametrize(
    "names", [("000.jpg",), ("000.jpg", "001.png"), ("000.jpg", "page.png")]
)
def test_numbered_files_report_skips_without_changing_mapping_contract(
    tmp_path, ext_config, mock_image_processor, names
):
    sources = [tmp_path / name for name in names]
    for source in sources:
        source.write_bytes(source.name.encode())
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)

    result = renamer.run({"export_csv": True})

    expected_changes = []
    expected_rows = []
    expected_report = [list(HEADER)]
    for index, source in enumerate(sources):
        target = source.with_name(f"{index:03d}{source.suffix}")
        if source != target:
            expected_changes.append(PathChange(source, target))
            expected_rows.append([str(tmp_path), source.name, target.name])
        expected_report.append(
            [
                str(source),
                str(target),
                f"{len(source.name.encode()) / 1024:.2f}",
                f"{len(source.name.encode()) / 1024:.2f}",
                "100.00%",
                (Status.SKIPPED if source == target else Status.SUCCEEDED).value,
                "",
            ]
        )
    assert result.rows == expected_rows
    assert result.path_changes == expected_changes
    assert len(result.report_paths) == 1
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == expected_report


@pytest.mark.parametrize("name", ["cover.jpg", "000.jpg", "page.jpg"])
def test_no_export_does_not_collect_sizes_or_result_objects(
    tmp_path, ext_config, mock_image_processor, name
):
    source = tmp_path / name
    source.write_bytes(b"image")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    original_stat = Path.stat

    def forbid_source_stat(path, *args, **kwargs):
        if path == source:
            raise AssertionError("未导出时不应为报告读取文件大小")
        return original_stat(path, *args, **kwargs)

    with (
        patch.object(Path, "stat", forbid_source_stat),
        patch(
            "koma.core.renamer.ConversionResult",
            side_effect=AssertionError("未导出时不应创建报告结果"),
        ),
    ):
        rows = renamer._rename_files_in_dir(tmp_path, [source], True)

    target = source if name == "cover.jpg" else tmp_path / "000.jpg"
    assert target.read_bytes() == b"image"
    assert rows == ([[str(tmp_path), name, "000.jpg"]] if name == "page.jpg" else [])


def test_export_reads_sizes_before_any_move(tmp_path, ext_config, mock_image_processor):
    sources = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    targets = [tmp_path / "000.jpg", tmp_path / "001.jpg"]
    for source in sources:
        source.write_bytes(source.name.encode())
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    report_results = []
    changes = []
    original_stat = Path.stat
    started = False
    protected_paths = {*sources, *targets}

    def guarded_stat(path, *args, **kwargs):
        if started and path in protected_paths:
            raise AssertionError("移动后不能再为报告读取文件大小")
        return original_stat(path, *args, **kwargs)

    def start_move(source, target):
        nonlocal started
        started = True
        move_no_replace(source, target)

    with (
        patch.object(Path, "stat", guarded_stat),
        patch("koma.core.renamer.move_no_replace", side_effect=start_move),
    ):
        rows = renamer._rename_files_in_dir(
            tmp_path, sources, True, path_changes=changes, report_results=report_results
        )

    assert changes == [
        PathChange(source, target)
        for source, target in zip(sources, targets, strict=True)
    ]
    assert rows == [
        [str(tmp_path), source.name, target.name]
        for source, target in zip(sources, targets, strict=True)
    ]
    assert report_results == [
        ConversionResult(source, 5, 5, Status.SUCCEEDED, output_path=target)
        for source, target in zip(sources, targets, strict=True)
    ]


@pytest.mark.parametrize("failure_call", [1, 2])
def test_staging_failure_reports_original_locations_without_false_success(
    tmp_path, ext_config, mock_image_processor, failure_call
):
    sources = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for source in sources:
        source.write_bytes(source.name.encode())
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    calls = 0

    def fail_staging(source, target):
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise OSError("无法暂存")
        move_no_replace(source, target)

    scanned = ScanResult()
    scanned.to_copy = sources
    with (
        patch("koma.core.renamer.Scanner") as scanner,
        patch("koma.core.renamer.move_no_replace", side_effect=fail_staging),
        pytest.raises(RenameBatchError) as error,
    ):
        scanner.return_value.run.return_value = iter([(tmp_path, scanned)])
        renamer.run({"export_csv": True})

    assert error.value.rows == []
    assert error.value.path_changes == []
    assert len(error.value.report_paths) == 1
    with error.value.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            list(HEADER),
            *[
                [
                    str(source),
                    str(source),
                    "0.00",
                    "0.00",
                    "100.00%",
                    Status.FAILED.value,
                    "无法暂存",
                ]
                for source in sources
            ],
        ]
    for source in sources:
        assert source.read_bytes() == source.name.encode()
    assert not list(tmp_path.glob(f"{KOMA_TMP_PREFIX}*"))


@pytest.mark.parametrize("suffix", [".zip", ".cbz"])
@pytest.mark.parametrize("preserve_structure", [False, True])
def test_archive_csv_uses_logical_member_paths_and_member_kb_sizes(
    tmp_path, ext_config, mock_image_processor, suffix, preserve_structure
):
    archive = tmp_path / f"漫画 原名{suffix}"
    target = archive.with_suffix(".zip")
    members = {
        "pages/000.webp": b"cover",
        "pages/page2.jpg": b"two",
        "pages/page10.png": b"image-ten",
    }
    with zipfile.ZipFile(archive, "w") as stream:
        for member, content in members.items():
            stream.writestr(member, content)
        stream.writestr("pages/说明.txt", b"keep")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    scanned = ScanResult()
    scanned.archives = [archive]
    with (
        patch("koma.core.renamer.Scanner") as scanner,
        patch(
            "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
        ),
    ):
        scanner.return_value.run.return_value = iter([(tmp_path, scanned)])
        result = renamer.run(
            {"include_archives": True, "export_csv": True},
            preserve_archive_structure=preserve_structure,
        )

    assert result.path_changes == [PathChange(archive, target)]
    prefix = "pages/" if preserve_structure else ""
    assert result.rows == [
        [
            f"📦 {archive} -> {target}",
            f"{prefix}page2.jpg".replace("/", os.sep),
            f"{prefix}001.jpg".replace("/", os.sep),
        ],
        [
            f"📦 {archive} -> {target}",
            f"{prefix}page10.png".replace("/", os.sep),
            f"{prefix}002.png".replace("/", os.sep),
        ],
    ]
    expected = [list(HEADER)]
    for index, (member, content) in enumerate(members.items()):
        source_path = f"{archive}!/{member}"
        new_member = f"{prefix}{index:03d}{Path(member).suffix}"
        target_path = f"{target}!/{new_member}"
        expected.append(
            [
                source_path,
                target_path,
                f"{len(content) / 1024:.2f}",
                f"{len(content) / 1024:.2f}",
                "100.00%",
                (
                    Status.SKIPPED if source_path == target_path else Status.SUCCEEDED
                ).value,
                "",
            ]
        )
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == expected
    with zipfile.ZipFile(target) as stream:
        assert stream.read(f"{prefix}说明.txt") == b"keep"


@pytest.mark.parametrize("name", ["cover.jpg", "000.jpg"])
def test_archive_format_change_reports_members_even_without_rename_rows(
    tmp_path, ext_config, mock_image_processor, name
):
    archive = tmp_path / "comic.cbz"
    target = archive.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(f"pages/{name}", b"image")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    with patch(
        "koma.core.cleanup.send2trash", side_effect=lambda path: Path(path).unlink()
    ) as trash:
        result = renamer.run({"include_archives": True, "export_csv": True})

    assert result.rows == []
    assert result.path_changes == [PathChange(archive, target)]
    trash.assert_called_once_with(str(archive))
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            list(HEADER),
            [
                f"{archive}!/pages/{name}",
                f"{target}!/{name}",
                "0.00",
                "0.00",
                "100.00%",
                Status.SUCCEEDED.value,
                "",
            ],
        ]
    with zipfile.ZipFile(target) as stream:
        assert stream.read(name) == b"image"


def test_archive_internal_rename_failure_does_not_publish_temporary_results(
    tmp_path, ext_config, mock_image_processor
):
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("page.jpg", b"image")
    original = archive.read_bytes()
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    report_results = []
    changes = []
    calls = 0

    def fail_publication(source, target):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("成员改名失败")
        move_no_replace(source, target)

    with (
        patch("koma.core.renamer.move_no_replace", side_effect=fail_publication),
        patch("koma.core.cleanup.send2trash") as trash,
        pytest.raises(RuntimeError, match="压缩包内重命名失败"),
    ):
        renamer._process_archive(
            archive, path_changes=changes, report_results=report_results
        )

    assert changes == []
    assert report_results == []
    assert archive.read_bytes() == original
    trash.assert_not_called()


@pytest.mark.parametrize("cleanup_stage", ["extracted", "owned_pack", "cancelled"])
def test_archive_cleanup_failure_keeps_committed_mapping_and_csv(
    tmp_path, ext_config, mock_image_processor, cleanup_stage
):
    archive = tmp_path / "comic.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("page.jpg", b"page")
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    renamer.archive_handler.seven_zip = None
    scanned = ScanResult()
    scanned.archives = [archive]
    original_temporary_directory = tempfile.TemporaryDirectory
    original_rmtree = shutil.rmtree
    control = TaskControl("rename", lambda event: None)

    @contextmanager
    def fail_extracted_cleanup(*args, **kwargs):
        with original_temporary_directory(*args, **kwargs) as directory:
            yield directory
        if kwargs.get("prefix") == "koma_rename_":
            if cleanup_stage == "cancelled":
                raise TaskCancelled("清理时取消")
            raise OSError("解压目录清理失败")

    def fail_pack_cleanup(path, *args, **kwargs):
        original_rmtree(path, *args, **kwargs)
        if Path(path).name.startswith(KOMA_TMP_PREFIX):
            raise OSError("打包目录清理失败")

    with ExitStack() as stack:
        scanner = stack.enter_context(patch("koma.core.renamer.Scanner"))
        scanner.return_value.run.return_value = iter([(tmp_path, scanned)])
        stack.enter_context(
            patch(
                "koma.core.cleanup.send2trash",
                side_effect=lambda path: Path(path).unlink(),
            )
        )
        if cleanup_stage == "owned_pack":
            stack.enter_context(
                patch("koma.core.renamer.shutil.rmtree", side_effect=fail_pack_cleanup)
            )
        else:
            stack.enter_context(
                patch(
                    "koma.core.renamer.tempfile.TemporaryDirectory",
                    side_effect=fail_extracted_cleanup,
                )
            )
        expected_error = (
            TaskCancelled if cleanup_stage == "cancelled" else RenameBatchError
        )
        with pytest.raises(expected_error) as error:
            renamer.run(
                {"include_archives": True, "export_csv": True},
                control=control,
                owned_root=tmp_path if cleanup_stage == "owned_pack" else None,
            )

    committed = control.results[-1] if cleanup_stage == "cancelled" else error.value
    assert tuple(committed.path_changes) == (PathChange(archive, archive),)
    assert len(committed.report_paths) == 1
    if cleanup_stage != "cancelled":
        assert committed.rows == [[f"📦 {archive} -> {archive}", "page.jpg", "000.jpg"]]
    with committed.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            list(HEADER),
            [
                f"{archive}!/page.jpg",
                f"{archive}!/000.jpg",
                "0.00",
                "0.00",
                "100.00%",
                Status.SUCCEEDED.value,
                "",
            ],
        ]
    with zipfile.ZipFile(archive) as stream:
        assert stream.read("000.jpg") == b"page"


@pytest.mark.parametrize("failure_stage", ["writing", "publication"])
def test_report_failure_preserves_previous_csv_atomically(
    tmp_path, ext_config, mock_image_processor, failure_stage
):
    report = tmp_path / "rename_report_123_feedbeef.csv"
    previous = b"previous report must survive"
    report.write_bytes(previous)
    renamer = Renamer(tmp_path, ext_config, mock_image_processor)
    results = [
        ConversionResult(
            tmp_path / "page.jpg",
            4,
            4,
            Status.SUCCEEDED,
            output_path=tmp_path / "000.jpg",
        )
    ]
    with ExitStack() as stack:
        stack.enter_context(patch("koma.core.renamer.time.time", return_value=123))
        token = stack.enter_context(patch("koma.core.renamer.uuid.uuid4"))
        token.return_value.hex = "feedbeef"
        if failure_stage == "writing":
            writer = stack.enter_context(patch("koma.core.report.csv.writer"))
            writer.return_value.writerow.side_effect = OSError("报告写入失败")
        else:
            stack.enter_context(
                patch(
                    "koma.core.file_safety.os.replace",
                    side_effect=OSError("报告发布失败"),
                )
            )
        with pytest.raises(OSError) as error:
            renamer._write_csv_report(results)

    assert str(report) in str(error.value)
    assert isinstance(error.value.__cause__, OSError)
    assert report.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [report]
