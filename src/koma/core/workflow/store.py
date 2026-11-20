"""工作流定义的原子持久化，不把显示名称用于路径。"""

import copy
import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from natsort import natsorted

from koma.core.file_safety import atomic_output, move_no_replace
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


class WorkflowStore:
    def __init__(self, config_dir: Path):
        self.config_dir = Path(config_dir).absolute()
        self.directory = self.config_dir / "workflows"
        self._loaded: dict[str, str] = {}

    @staticmethod
    def _reject_links(path: Path) -> None:
        for item in (path, *path.parents):
            if item.is_symlink() or item.is_junction():
                raise OSError(f"工作流路径不能经过链接: {item}")

    def _path(self, workflow_id: str) -> Path:
        validate_id(workflow_id)
        path = self.directory / f"{workflow_id}.json"
        self._reject_links(path)
        return path

    def _read(self, workflow_id: str) -> tuple[WorkflowDefinition, str]:
        path = self._path(workflow_id)
        content = path.read_bytes()
        try:
            data = json.loads(content, object_pairs_hook=self._unique_keys)
            definition = from_dict(data)
        except (ValueError, TypeError, KeyError) as error:
            raise WorkflowFormatError(f"工作流文件损坏 {path}: {error}") from error
        if definition.id != workflow_id:
            raise WorkflowFormatError(f"工作流文件名 ID 与嵌入 ID 不一致: {path}")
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
                definition, _ = self._read(path.stem)
                entries.append(WorkflowEntry(definition.id, definition.name, None))
            except (OSError, ValueError, TypeError) as error:
                errors.append(WorkflowEntry(path.stem, None, str(error)))
        return natsorted(entries, key=lambda entry: entry.name or "") + natsorted(
            errors, key=lambda entry: entry.id
        )

    def load(self, workflow_id: str) -> WorkflowDefinition:
        definition, fingerprint = self._read(workflow_id)
        self._loaded[workflow_id] = fingerprint
        return definition

    def save(self, definition: WorkflowDefinition, *, create: bool = False) -> None:
        data = to_dict(definition)
        path = self._path(definition.id)
        # 修改必须来自当前存储实例已载入/创建的版本，损坏文件不会被覆盖。
        if not create:
            if definition.id not in self._loaded:
                raise ValueError("修改前必须先载入已存在的工作流")
            _, current = self._read(definition.id)
            if current != self._loaded[definition.id]:
                raise RuntimeError("工作流文件已被外部修改，请重新载入后编辑")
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

        if create:
            with tempfile.TemporaryDirectory(
                prefix=".koma-workflow-", dir=self.directory
            ) as temporary:
                staged = Path(temporary) / path.name
                write_file(staged)
                self._reject_links(path)
                move_no_replace(staged, path)
        else:
            with atomic_output(path) as staged:
                write_file(staged)
                self._reject_links(path)
        self._loaded[definition.id] = hashlib.sha256(content).hexdigest()

    def delete(self, workflow_id: str) -> None:
        path = self._path(workflow_id)
        path.unlink()
        self._loaded.pop(workflow_id, None)

    def duplicate(self, draft: WorkflowDefinition, name: str) -> WorkflowDefinition:
        cloned = copy.deepcopy(draft)
        cloned.id = uuid.uuid4().hex
        cloned.name = name
        for node in cloned.nodes:
            node.id = uuid.uuid4().hex
        self.save(cloned, create=True)
        return cloned
