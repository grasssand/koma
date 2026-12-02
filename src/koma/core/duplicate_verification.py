"""封面自动删除的完整内容核验；相似封面本身不是删除依据。"""

import hashlib
import stat
import tempfile
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from natsort import natsorted

from koma.core.archive import ArchiveHandler
from koma.core.selection import (
    DuplicateCandidate,
    DuplicatePlan,
    path_stamp,
    select_newest,
)
from koma.core.task import Issue, TaskCancelled, TaskControl

type _Version = tuple[int, int, int, int, int, int]
type _Inventory = tuple[tuple[str, bool, _Version], ...]


def _version(path: Path) -> _Version:
    info = path.lstat()
    if (
        path.is_symlink()
        or path.is_junction()
        or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
    ):
        raise ValueError(f"内容核验拒绝链接或特殊文件：{path}")
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _inventory(root: Path, control: TaskControl) -> _Inventory:
    def fail(error: OSError) -> None:
        raise error

    control.checkpoint()
    rows = [(".", True, _version(root))]
    if not root.is_dir():
        raise ValueError("核验目录已被替换")
    for folder, directories, files in root.walk(on_error=fail):
        control.checkpoint()
        for name in (*directories, *files):
            control.checkpoint()
            path = folder / name
            version = _version(path)
            rows.append(
                (path.relative_to(root).as_posix(), stat.S_ISDIR(version[2]), version)
            )
    return tuple(natsorted(rows, key=lambda row: row[0]))


def _stream_hash(stream: BinaryIO, control: TaskControl) -> bytes:
    digest = hashlib.sha256()
    while True:
        control.checkpoint()
        block = stream.read(1024 * 1024)
        if not block:
            return digest.digest()
        digest.update(block)


def _entries_hash(entries: dict[str, bytes | None]) -> bytes:
    digest = hashlib.sha256()
    for name in natsorted(entries):
        encoded = name.encode("utf-8", errors="surrogatepass")
        content = entries[name]
        digest.update(b"D" if content is None else b"F")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        if content is not None:
            digest.update(content)
    return digest.digest()


def _directory_hash(root: Path, control: TaskControl) -> tuple[bytes, _Inventory]:
    inventory = _inventory(root, control)
    entries: dict[str, bytes | None] = {}
    for relative, directory, _ in inventory:
        control.checkpoint()
        if relative == ".":
            continue
        if directory:
            entries[relative] = None
        else:
            with (root / relative).open("rb") as stream:
                entries[relative] = _stream_hash(stream, control)
    if not any(value is not None for value in entries.values()):
        raise ValueError("没有可核验的文件，已保留")
    if _inventory(root, control) != inventory:
        raise RuntimeError("内容核验期间目录或内层文件已变化")
    return _entries_hash(entries), inventory


def _zip_hash(path: Path, control: TaskControl) -> bytes:
    entries: dict[str, bytes | None] = {}
    with zipfile.ZipFile(path) as archive:
        infos = []
        names = set()
        for info in archive.infolist():
            control.checkpoint()
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if (
                not parts
                or name.startswith("/")
                or ".." in parts
                or any(":" in part for part in parts)
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError("归档成员不安全，不能确认内容一致")
            normalized = "/".join(parts)
            if normalized in names:
                raise ValueError("归档含重复成员，不能确认内容一致")
            names.add(normalized)
            infos.append((normalized, info, name.endswith("/")))
        top = {name.split("/", 1)[0] for name, _, _ in infos}
        unwrap = len(top) == 1 and all(
            "/" in name or directory for name, _, directory in infos
        )
        for name, info, directory in infos:
            control.checkpoint()
            if unwrap:
                name = name.split("/", 1)[1] if "/" in name else ""
            if not name:
                continue
            for parent in PurePosixPath(name).parents:
                if parent != PurePosixPath("."):
                    key = parent.as_posix()
                    if key in entries and entries[key] is not None:
                        raise ValueError("归档成员存在文件与目录冲突")
                    entries[key] = None
            if name in entries and (not directory or entries[name] is not None):
                raise ValueError("归档成员存在文件与目录冲突")
            if directory:
                entries[name] = None
            else:
                with archive.open(info) as stream:
                    entries[name] = _stream_hash(stream, control)
    if not any(value is not None for value in entries.values()):
        raise ValueError("归档没有可核验的文件，已保留")
    return _entries_hash(entries)


@dataclass(frozen=True)
class _ContentSnapshot:
    path: Path
    signature: bytes
    version: _Version
    inventory: _Inventory | None = None

    def check(self, control: TaskControl) -> None:
        control.checkpoint()
        if _version(self.path) != self.version or (
            self.inventory is not None
            and _inventory(self.path, control) != self.inventory
        ):
            raise RuntimeError(f"内容核验后来源或保留项已变化，未删除：{self.path}")


def _snapshot(
    candidate: DuplicateCandidate, handler: ArchiveHandler, control: TaskControl
) -> _ContentSnapshot:
    path = candidate.path
    control.checkpoint()
    if path_stamp(path) != candidate.stamp:
        raise RuntimeError("候选在分析后已变化")
    version = _version(path)
    if not candidate.is_archive:
        signature, inventory = _directory_hash(path, control)
    elif path.suffix.lower() in {".zip", ".cbz"}:
        signature = _zip_hash(path, control)
        inventory = None
    else:
        with tempfile.TemporaryDirectory(prefix="koma_verify_") as temporary:
            extracted = handler.extract(path, Path(temporary), control=control)
            signature, _ = _directory_hash(extracted.root, control)
        inventory = None
    snapshot = _ContentSnapshot(path, signature, version, inventory)
    snapshot.check(control)
    return snapshot


@dataclass(frozen=True)
class VerifiedSelection:
    selected_ids: set[str]
    snapshots: dict[str, _ContentSnapshot]
    witnesses: dict[str, str]
    issues: tuple[Issue, ...]

    def check(self, candidate_ids: tuple[str, ...], control: TaskControl) -> None:
        """删除前重查待删项及其完整内容一致的保留项，不能只检查目录 mtime。"""
        for candidate_id in candidate_ids:
            self.snapshots[candidate_id].check(control)
            self.snapshots[self.witnesses[candidate_id]].check(control)


def verify_duplicate_selection(
    plan: DuplicatePlan,
    selected: set[str],
    handler: ArchiveHandler,
    control: TaskControl,
    progress: Callable[[int, int, str], None],
) -> VerifiedSelection:
    """只缩减自动删除集合：完整文件及相对结构一致才可删除，其余保留。"""
    snapshots = {}
    issues = []
    relevant = {
        candidate_id
        for ids in plan.groups.values()
        if selected.intersection(ids)
        for candidate_id in ids
    }
    candidates = [
        candidate for candidate in plan.candidates if candidate.id in relevant
    ]
    for index, candidate in enumerate(candidates, start=1):
        control.checkpoint()
        progress(index, len(candidates), f"核验完整内容：{candidate.path.name}")
        try:
            snapshots[candidate.id] = _snapshot(candidate, handler, control)
        except TaskCancelled:
            raise
        except (
            OSError,
            RuntimeError,
            ValueError,
            zipfile.BadZipFile,
            zlib.error,
        ) as error:
            issues.append(
                Issue(str(candidate.path), f"无法确认完整内容，已保留：{error}")
            )
    verified_groups = {}
    for group_id, ids in plan.groups.items():
        buckets = defaultdict(list)
        for candidate_id in ids:
            if candidate_id in snapshots:
                buckets[snapshots[candidate_id].signature].append(candidate_id)
        for signature, bucket in buckets.items():
            if len(bucket) > 1:
                verified_groups[f"{group_id}:{signature.hex()}"] = tuple(bucket)
    verified_ids = {value for ids in verified_groups.values() for value in ids}
    verified_plan = replace(
        plan,
        candidates=tuple(c for c in plan.candidates if c.id in verified_ids),
        groups=verified_groups,
    )
    safe_selection = selected.intersection(select_newest(verified_plan))
    witnesses = {}
    for ids in verified_groups.values():
        retained = next(value for value in ids if value not in safe_selection)
        for value in ids:
            if value in safe_selection:
                witnesses.setdefault(value, retained)
    failed = {issue.path for issue in issues}
    for candidate in candidates:
        if (
            candidate.id in selected - safe_selection
            and str(candidate.path) not in failed
        ):
            issues.append(
                Issue(
                    str(candidate.path),
                    "内容核验保护：保留该内容的最新项"
                    if candidate.id in verified_ids
                    else "封面相似但完整内容未确认一致，已保留",
                )
            )
    return VerifiedSelection(safe_selection, snapshots, witnesses, tuple(issues))
