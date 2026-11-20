import zipfile

import pytest

from koma.core.cleanup import delete_owned_path, publish_cleaned_archive
from koma.core.operation_models import CleanOptions
from koma.core.operations import OperationService
from koma.core.task import ReviewDecision, TaskControl


def service(global_config, mock_image_processor):
    instance = OperationService(
        global_config, TaskControl("clean", lambda _: None), lambda _: None
    )
    instance.processor = mock_image_processor
    return instance


def test_archive_review_preserves_unselected_members(
    tmp_path, global_config, mock_image_processor
):
    root = tmp_path / "漫画"
    root.mkdir()
    original = {
        "Thumbs.db": b"system",
        "__MACOSX/info": b"mac",
        "pages/2.png": b"page",
        "pages/ad.url": b"ad",
        "pages/readme.txt": b"keep",
    }
    source = root / "作品.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for name, data in original.items():
            archive.writestr(name, data)
    before = source.read_bytes(), source.stat().st_mtime_ns
    workspace = tmp_path / "session"
    workspace.mkdir()
    output = tmp_path / "输出"
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root, CleanOptions(enable_archive_scan=True), workspace, archive_output=output
    )
    assert not output.exists()
    selected = next(
        candidate.id
        for candidate in plan.candidates
        if candidate.member_path == "pages/ad.url"
    )
    result = instance.apply_clean(plan, ReviewDecision("apply", (selected,)))
    assert result.status == "succeeded"
    with zipfile.ZipFile(result.published_paths[0]) as archive:
        assert {
            name: archive.read(name)
            for name in archive.namelist()
            if not name.endswith("/")
        } == {name: data for name, data in original.items() if name != "pages/ad.url"}
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


def test_skip_does_not_publish_or_delete(tmp_path, global_config, mock_image_processor):
    root = tmp_path / "input"
    root.mkdir()
    junk = root / "junk.url"
    junk.write_text("keep")
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(), workspace)
    result = instance.apply_clean(plan, ReviewDecision("skip"), owned_root=root)
    assert result.status == "succeeded"
    assert junk.read_text() == "keep"


def test_replaced_candidate_is_retained(tmp_path, global_config, mock_image_processor):
    root = tmp_path / "input"
    root.mkdir()
    junk = root / "junk.url"
    junk.write_text("old")
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(), workspace)
    junk.write_text("new entity with different size")
    result = instance.apply_clean(
        plan, ReviewDecision("apply", (plan.candidates[0].id,)), owned_root=root
    )
    assert result.status == "failed"
    assert result.issues
    assert junk.exists()


def test_owned_delete_rejects_root_and_external(tmp_path):
    owned = tmp_path / "owned"
    owned.mkdir()
    with pytest.raises(ValueError):
        delete_owned_path(owned, owned)
    external = tmp_path / "external"
    external.write_text("keep")
    with pytest.raises(ValueError):
        delete_owned_path(external, owned)
    assert external.read_text() == "keep"


def test_directory_archive_publication_does_not_replace(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "book.zip"
    content = tmp_path / "content"
    content.mkdir()
    (content / "page.png").write_bytes(b"image")
    output = tmp_path / "output"
    (output / "book").mkdir(parents=True)
    published = publish_cleaned_archive(
        content, source, source_root, output, repack=False, pack_format="zip"
    )
    assert published != output / "book"
    assert list((output / "book").iterdir()) == []
    assert (published / "page.png").read_bytes() == b"image"
