"""按工作流名称原子保存 JSON；同名覆盖需确认，旧 ID 文件保存时迁移。"""

import copy
import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from natsort import natsorted

from koma.core.file_safety import atomic_output, move_no_replace, validate_prefix
from koma.core.workflow.model import (
    WorkflowDefinition,
    WorkflowFormatError,
    from_dict,
    to_dict,
    validate_id,
)


@dataclass(frozen=True)
class WorkflowEntry:
    id: str
    name: str | None
    error: str | None


class WorkflowNameConflictError(FileExistsError):
    """携带确认时的目标版本，禁止覆盖确认后被外部修改的文件。"""

    def __init__(self, path: Path, fingerprint: str):
        super().__init__(f"工作流名称已存在: {path}")
        self.path = path
        self.fingerprint = fingerprint


class WorkflowStore:
    def __init__(self, config_dir: Path):
        self.config_dir = Path(config_dir).resolve()
        self.directory = (self.config_dir / "workflows").resolve()
        self._loaded: dict[str, tuple[Path, str]] = {}

    @staticmethod
    def _reject_links(path: Path) -> None:
        for item in (path, *path.parents):
            if item.is_symlink() or item.is_junction():
                raise OSError(f"工作流路径不能经过链接: {item}")

    def _named_path(self, name: str) -> Path:
        validate_prefix(name)
        if (
            not name
            or name != name.strip()
            or name.endswith(".")
            or re.fullmatch(
                r"(?i:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", name.split(".")[0]
            )
        ):
            raise ValueError(
                "工作流名称不能用作文件名，请去掉首尾空白、尾部句点或保留设备名"
            )
        path = self.directory / f"{name}.json"
        self._reject_links(path)
        return path

    def _path(self, workflow_id: str) -> Path:
        validate_id(workflow_id)
        self._reject_links(self.directory)
        loaded = self._loaded.get(workflow_id)
        if loaded is not None:
            path = loaded[0]
            definition, _ = self._read_file(path)
            if definition.id != workflow_id:
                raise WorkflowFormatError(f"工作流文件 ID 已被更改: {path}")
        matches = []
        for candidate in self.directory.glob("*.json"):
            try:
                definition, _ = self._read_file(candidate)
            except (OSError, ValueError, TypeError):
                continue
            if definition.id == workflow_id:
                matches.append(candidate)
        if len(matches) > 1:
            raise WorkflowFormatError(
                f"工作流 ID 重复，需先处理重复定义: {workflow_id}"
            )
        if matches:
            return matches[0]
        raise FileNotFoundError(f"找不到工作流: {workflow_id}")

    def _read(self, workflow_id: str) -> tuple[WorkflowDefinition, str]:
        return self._read_file(self._path(workflow_id))

    def _read_file(self, path: Path) -> tuple[WorkflowDefinition, str]:
        self._reject_links(path)
        content = path.read_bytes()
        try:
            data = json.loads(content, object_pairs_hook=self._unique_keys)
            definition = from_dict(data)
        except (ValueError, TypeError, KeyError) as error:
            raise WorkflowFormatError(f"工作流文件损坏 {path}: {error}") from error
        return definition, hashlib.sha256(content).hexdigest()

    @staticmethod
    def _unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise WorkflowFormatError(f"JSON 字段重复: {key}")
            result[key] = value
        return result

    def list(self) -> list[WorkflowEntry]:
        self._reject_links(self.directory)
        if not self.directory.exists():
            return []
        entries = []
        errors = []
        for path in self.directory.glob("*.json"):
            try:
                definition, _ = self._read_file(path)
                entries.append(WorkflowEntry(definition.id, definition.name, None))
            except (OSError, ValueError, TypeError) as error:
                errors.append(WorkflowEntry(path.stem, None, str(error)))
        ids = [entry.id for entry in entries]
        entries = [
            WorkflowEntry(entry.id, entry.name, "工作流 ID 重复")
            if ids.count(entry.id) > 1
            else entry
            for entry in entries
        ]
        return natsorted(entries, key=lambda entry: entry.name or "") + natsorted(
            errors, key=lambda entry: entry.id
        )

    def load(self, workflow_id: str) -> WorkflowDefinition:
        definition, fingerprint = self._read(workflow_id)
        self._loaded[workflow_id] = (self._path(workflow_id), fingerprint)
        return definition

    def save(
        self,
        definition: WorkflowDefinition,
        *,
        create: bool = False,
        overwrite: WorkflowNameConflictError | None = None,
    ) -> None:
        data = to_dict(definition)
        path = self._named_path(definition.name)
        old_path = None
        expected = None
        if create:
            try:
                self._path(definition.id)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError("工作流 ID 已存在")
        else:
            if definition.id not in self._loaded:
                raise ValueError("修改前必须先载入已存在的工作流")
            old_path, expected = self._loaded[definition.id]
            _, current = self._read(definition.id)
            if current != expected:
                raise RuntimeError("工作流文件已被外部修改，请重新载入后编辑")
        same_path = old_path == path
        target_stamp = expected if same_path else None
        if not same_path and path.exists():
            _, target_stamp = self._read_file(path)
            if overwrite is None:
                raise WorkflowNameConflictError(path, target_stamp)
            if overwrite.path != path or overwrite.fingerprint != target_stamp:
                raise RuntimeError("同名工作流在确认后已被外部修改，请重新确认")
        elif overwrite is not None:
            raise RuntimeError("同名工作流在确认后已变化，请重新确认")
        content = (
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._reject_links(path)

        def write_file(staged: Path):
            with staged.open("xb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

        with tempfile.TemporaryDirectory(
            prefix=".koma-workflow-", dir=self.directory
        ) as temporary:
            staged = Path(temporary) / path.name
            write_file(staged)
            self._reject_links(path)
            if old_path is not None:
                _, current = self._read_file(old_path)
                if current != expected:
                    raise RuntimeError("工作流文件已被外部修改，请重新载入后编辑")
            if target_stamp is not None:
                _, current = self._read_file(path)
                if current != target_stamp:
                    raise RuntimeError("同名工作流在确认后已被外部修改，请重新确认")
            backup = None
            backup_root = None
            if old_path is not None and not same_path:
                backup_root = Path(
                    tempfile.mkdtemp(
                        prefix=".koma-workflow-original-", dir=self.directory
                    )
                )
                backup = backup_root / old_path.name
                try:
                    move_no_replace(old_path, backup)
                except OSError:
                    backup_root.rmdir()
                    raise
            committed = False
            try:
                if target_stamp is None:
                    move_no_replace(staged, path)
                else:
                    # 原子替换只用于自身更新或用户确认过的同名版本。
                    with atomic_output(path) as replacement:
                        move_no_replace(staged, replacement)
                committed = True
            except OSError as error:
                if backup is not None:
                    try:
                        move_no_replace(backup, old_path)
                    except OSError as recovery_error:
                        raise RuntimeError(
                            f"保存失败且恢复失败，原定义保留在 {backup}: {recovery_error}"
                        ) from error
                raise
            finally:
                if backup_root is not None:
                    if committed:
                        backup.unlink()
                    if not backup.exists():
                        backup_root.rmdir()
        self._loaded[definition.id] = (path, hashlib.sha256(content).hexdigest())
        for workflow_id, (loaded_path, _) in list(self._loaded.items()):
            if workflow_id != definition.id and loaded_path == path:
                self._loaded.pop(workflow_id)

    def delete(self, workflow_id: str) -> None:
        path = self._path(workflow_id)
        path.unlink()
        self._loaded.pop(workflow_id, None)

    def duplicate(
        self,
        draft: WorkflowDefinition,
        name: str,
        *,
        overwrite: WorkflowNameConflictError | None = None,
    ) -> WorkflowDefinition:
        cloned = copy.deepcopy(draft)
        cloned.id = uuid.uuid4().hex
        cloned.name = name
        for node in cloned.nodes:
            node.id = uuid.uuid4().hex
        self.save(cloned, create=True, overwrite=overwrite)
        return cloned
