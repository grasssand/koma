"""查重候选与删除选择规划，不执行文件变更。"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from natsort import natsorted

if TYPE_CHECKING:
    from koma.core.deduplicator import DuplicateItem


@dataclass(frozen=True)
class DuplicateCandidate:
    id: str
    path: Path
    group_ids: tuple[str, ...]
    stamp: tuple[int, int, int, int]
    mtime_ns: int
    is_archive: bool


@dataclass(frozen=True)
class DuplicatePlan:
    candidates: tuple[DuplicateCandidate, ...]
    groups: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class DeletionOperation:
    path: Path
    candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class DeletionPlan:
    operations: tuple[DeletionOperation, ...]
    blocked_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]


def path_stamp(path: Path) -> tuple[int, int, int, int]:
    """记录实体及内容版本；失联必须由调用者报告，不能伪造快照。"""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _resolved(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError):
        return Path(os.path.abspath(path))


def _entity_key(candidate: DuplicateCandidate) -> tuple:
    dev, ino, _, _ = candidate.stamp
    if ino:
        return "stat", dev, ino
    return "path", os.path.normcase(str(_resolved(candidate.path)))


def _path_order(path: Path) -> tuple[str, str]:
    name = path.as_posix()
    return name.casefold(), name


def build_duplicate_plan(
    groups: Mapping[str, list["DuplicateItem"]],
) -> DuplicatePlan:
    """合并同组、跨组及硬链接别名，每个实体仅生成一个候选。"""
    entities: dict[tuple, DuplicateCandidate] = {}
    group_keys: dict[str, list[tuple]] = {}
    for group_id in natsorted(groups):
        group_keys[group_id] = []
        for item in natsorted(groups[group_id], key=lambda item: str(item.path)):
            path = _resolved(item.path)
            stamp = path_stamp(path)
            candidate = DuplicateCandidate(
                str(len(entities)), path, (group_id,), stamp, stamp[3], item.is_archive
            )
            key = _entity_key(candidate)
            existing = entities.get(key)
            if existing is None:
                entities[key] = candidate
            else:
                group_ids = existing.group_ids
                if group_id not in group_ids:
                    group_ids += (group_id,)
                representative = min((existing.path, path), key=_path_order)
                entities[key] = DuplicateCandidate(
                    existing.id,
                    representative,
                    group_ids,
                    existing.stamp,
                    existing.mtime_ns,
                    existing.is_archive,
                )
            if key not in group_keys[group_id]:
                group_keys[group_id].append(key)
    return DuplicatePlan(
        tuple(entities.values()),
        {
            group_id: tuple(entities[key].id for key in keys)
            for group_id, keys in group_keys.items()
        },
    )


def select_newest(
    plan: DuplicatePlan, modified_ns: Mapping[str, int] | None = None
) -> set[str]:
    """返回待删 ID；各组先全局保留最新项，时间并列按相对路径择一。"""
    if not plan.candidates:
        return set()
    paths = {candidate.id: _resolved(candidate.path) for candidate in plan.candidates}
    try:
        common_root = Path(
            os.path.commonpath([str(path.parent) for path in paths.values()])
        )
    except ValueError:
        common_root = None

    def rank(candidate: DuplicateCandidate) -> tuple[int, str, str]:
        path = paths[candidate.id]
        relative = path.relative_to(common_root) if common_root is not None else path
        stamp = (
            modified_ns[candidate.id] if modified_ns is not None else candidate.mtime_ns
        )
        return -stamp, *_path_order(relative)

    candidates = {candidate.id: candidate for candidate in plan.candidates}
    retained = set()
    for ids in plan.groups.values():
        if ids:
            retained.add(min((candidates[id_] for id_ in ids), key=rank).id)
    return set(candidates) - retained


def plan_deletions(
    candidates: tuple[DuplicateCandidate, ...],
    selected_ids: set[str],
    *,
    require_survivor: bool,
    modified_ns: Mapping[str, int] | None = None,
) -> DeletionPlan:
    """保护未选实体及其祖先，并把选中的后代折叠进祖先操作。"""
    by_id = {candidate.id: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("查重候选 ID 重复")
    if selected_ids - by_id.keys():
        raise ValueError("选择包含不属于本次查重的候选")
    if modified_ns is not None:
        # 工作流必须提供完整来源时间，不能回退到工作副本的时间。
        for candidate in candidates:
            modified_ns[candidate.id]

    paths = {candidate.id: _resolved(candidate.path) for candidate in candidates}
    keys = {candidate.id: _entity_key(candidate) for candidate in candidates}
    blocked: set[str] = set()
    if require_survivor:
        groups: dict[str, set[str]] = {}
        for candidate in candidates:
            for group_id in candidate.group_ids:
                groups.setdefault(group_id, set()).add(candidate.id)
        for ids in groups.values():
            if ids <= selected_ids:
                blocked.update(ids)

    retained = set(by_id) - selected_ids | blocked
    while True:
        retained_keys = {keys[id_] for id_ in retained}
        newly_blocked = {
            id_
            for id_ in selected_ids - blocked
            if keys[id_] in retained_keys
            or any(paths[other].is_relative_to(paths[id_]) for other in retained)
        }
        if not newly_blocked:
            break
        blocked.update(newly_blocked)
        retained.update(newly_blocked)

    selected = selected_ids - blocked
    entities: dict[tuple, list[str]] = {}
    for candidate in candidates:
        if candidate.id in selected:
            entities.setdefault(keys[candidate.id], []).append(candidate.id)
    representatives = {
        key: min((paths[id_] for id_ in ids), key=_path_order)
        for key, ids in entities.items()
    }
    roots = natsorted(
        [
            (key, path)
            for key, path in representatives.items()
            if not any(
                other_key != key
                and any(
                    paths[id_] != other and paths[id_].is_relative_to(other)
                    for id_ in entities[key]
                )
                for other_key, other in representatives.items()
            )
        ],
        key=lambda pair: str(pair[1]),
    )
    # 一个硬链接实体即使在多个选中目录中出现，也只归属一个删除操作。
    owners = {}
    for key, ids in entities.items():
        owners[key] = next(
            root_key
            for root_key, root in roots
            if root_key == key or any(paths[id_].is_relative_to(root) for id_ in ids)
        )
    operations = [
        DeletionOperation(
            path,
            tuple(
                candidate.id
                for candidate in candidates
                if candidate.id in selected and owners[keys[candidate.id]] == key
            ),
        )
        for key, path in roots
    ]
    return DeletionPlan(
        tuple(operations),
        tuple(candidate.id for candidate in candidates if candidate.id in blocked),
        tuple(candidate.id for candidate in candidates if candidate.id in retained),
    )
