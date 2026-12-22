"""按单元执行局部节点，在查重和装订边界汇合；全部成功后才交给运行器发布。"""

import stat
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

from natsort import natsorted

from koma.config import GlobalConfig
from koma.core.cleanup import delete_owned_path, require_owned_path
from koma.core.file_safety import move_no_replace
from koma.core.task import (
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.upscale.cli import CLI_BATCH_SIZE
from koma.core.workflow.input import InputLoader
from koma.core.workflow.model import Dataset, WorkflowDefinition, WorkflowNode
from koma.core.workflow.nodes import NodeExecutor
from koma.core.workflow.storage import (
    UPSCALE_WINDOW_BYTES,
    UPSCALE_WINDOW_UNITS,
    ensure_space,
)


class NodeExecutionError(Exception):
    """节点的业务失败，携带已记录的结果而不发布部分数据集。"""

    def __init__(self, result: OperationResult) -> None:
        super().__init__("; ".join(issue.message for issue in result.issues))
        self.result = result


class WorkflowExecution:
    def __init__(
        self,
        config: GlobalConfig,
        run_dir: Path,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        assert_owned: Callable[[], None],
        results: dict[str, OperationResult],
        source_sizes: dict[str, int],
        converted_sources: set[str],
        cover_deduplicator=None,
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.work = run_dir / ".work"
        self.control = control
        self.emit = emit
        self.assert_owned = assert_owned
        self.results = results
        self.source_sizes = source_sizes
        self.converted_sources = converted_sources
        self.cover_deduplicator = cover_deduplicator

    def _mkdir(self, path: Path) -> None:
        self.assert_owned()
        for ancestor in (path, *path.parents):
            if ancestor.is_symlink() or ancestor.is_junction():
                raise ValueError(f"工作目录不能经过链接: {ancestor}")
        path.mkdir(parents=True)
        require_owned_path(path, self.work)

    def _state(self, node: WorkflowNode, state: str, message: str) -> None:
        self.emit(
            TaskEvent(self.control.task_id, node.id, "state", message, payload=state)
        )

    def _executor(self) -> NodeExecutor:
        self.assert_owned()
        root = self.work / "tasks" / uuid.uuid4().hex
        self._mkdir(root / ".work")
        executor = NodeExecutor(self.config, root, self.control, self.emit)
        executor.cover_deduplicator = self.cover_deduplicator
        return executor

    def _record(self, node: WorkflowNode, result: OperationResult) -> None:
        previous = self.results.get(node.id)
        if previous is not None:
            result = replace(
                result,
                issues=(*previous.issues, *result.issues),
                path_changes=(*previous.path_changes, *result.path_changes),
                published_paths=(*previous.published_paths, *result.published_paths),
                stats={
                    key: previous.stats.get(key, 0) + result.stats.get(key, 0)
                    for key in previous.stats.keys() | result.stats.keys()
                },
                conversion_results=(
                    *previous.conversion_results,
                    *result.conversion_results,
                ),
            )
        self.results[node.id] = result

    def _execute(
        self, executor: NodeExecutor, node: WorkflowNode, dataset: Dataset
    ) -> Dataset:
        self.control.checkpoint()
        self.assert_owned()
        self._state(node, "running", f"执行节点: {node.kind}")
        result_start = len(self.control.results)
        try:
            following, result = executor.execute(node, dataset)
        except TaskCancelled:
            parts = self.control.results[result_start:]
            if node.kind in {"convert", "upscale"}:
                parts = [self._map_page_results(dataset, part) for part in parts]
            if node.kind == "upscale":
                parts = [
                    self._map_path_changes(dataset, part, all_sources=True)
                    for part in parts
                ]
            self._record(
                node,
                OperationResult(
                    "cancelled",
                    tuple(issue for part in parts for issue in part.issues),
                    tuple(change for part in parts for change in part.path_changes),
                    stats={
                        key: sum(part.stats.get(key, 0) for part in parts)
                        for key in {key for part in parts for key in part.stats}
                    },
                    conversion_results=tuple(
                        converted
                        for part in parts
                        for converted in part.conversion_results
                    ),
                ),
            )
            raise
        if node.kind == "convert":
            for change in result.path_changes:
                if change.old_path.suffix.lower() in self.config.extensions.convert:
                    relative = change.old_path.relative_to(dataset.root).as_posix()
                    origin = dataset.origins.get(relative)
                    if origin is not None:
                        self.converted_sources.update(origin.source_paths)
        if node.kind in {"convert", "upscale"}:
            result = self._map_page_results(dataset, result)
        if node.kind in {"output", "upscale"}:
            result = self._map_path_changes(
                dataset, result, all_sources=node.kind == "upscale"
            )
        self._record(node, result)
        if result.status != "succeeded":
            self._state(node, "failed", f"节点停止: {result.status}")
            raise NodeExecutionError(result)
        self.source_sizes.update(following.source_sizes)
        following.source_sizes = self.source_sizes
        self.assert_owned()
        executor.reclaim_completed(node, dataset, following)
        return following

    @staticmethod
    def _map_page_results(dataset: Dataset, result: OperationResult) -> OperationResult:
        mapped = []
        for page in result.conversion_results:
            relative = Path(page.file).relative_to(dataset.root).as_posix()
            origin = dataset.origins[relative]
            mapped.extend(replace(page, file=source) for source in origin.source_paths)
        return replace(result, conversion_results=tuple(mapped))

    @staticmethod
    def _map_path_changes(
        dataset: Dataset, result: OperationResult, *, all_sources: bool
    ) -> OperationResult:
        """正常与取消终态共用原始身份，不能把临时副本当成报告来源。"""
        mapped = []
        for change in result.path_changes:
            relative = change.old_path.relative_to(dataset.root).as_posix()
            origin = dataset.origins[relative]
            sources = origin.source_paths if all_sources else origin.source_paths[:1]
            for source in sources:
                if "!/" in source:
                    archive, member = source.split("!/", 1)
                    mapped.append(PathChange(Path(archive), change.new_path, member))
                else:
                    mapped.append(
                        PathChange(Path(source), change.new_path, change.source_member)
                    )
        return replace(result, path_changes=tuple(mapped))

    def _aggregate(self, template: Dataset) -> Dataset:
        parent = self.work / "stages" / uuid.uuid4().hex
        self._mkdir(parent)
        root = parent / template.root.name
        self._mkdir(root)
        return replace(
            template,
            root=root,
            origins={".": template.origins["."]},
            source_sizes=self.source_sizes,
            archive_origins={},
        )

    def _move_contents(self, source: Path, target: Path) -> None:
        """同卷移动，不覆盖；中断时两边均属于恢复区。"""
        self.control.checkpoint()
        self.assert_owned()
        require_owned_path(source, self.work)
        require_owned_path(target, self.work)
        for path in natsorted(source.iterdir(), key=lambda item: item.name):
            self.control.checkpoint()
            require_owned_path(path, self.work)
            destination = target / path.name
            if path.is_dir() and destination.is_dir():
                require_owned_path(destination, self.work)
                self._move_contents(path, destination)
                path.rmdir()
            else:
                with self.control.commit_section():
                    self.assert_owned()
                    move_no_replace(path, destination)

    def _merge(
        self, aggregate: Dataset, dataset: Dataset, output_node: WorkflowNode | None
    ) -> None:
        old_root = dataset.root
        self._move_contents(old_root, aggregate.root)
        for relative, origin in dataset.origins.items():
            if relative != ".":
                aggregate.origins[relative] = origin
        aggregate.archive_origins.update(dataset.archive_origins)
        self.source_sizes.update(dataset.source_sizes)
        if output_node is not None:
            result = self.results[output_node.id]
            self.results[output_node.id] = replace(
                result,
                path_changes=tuple(
                    replace(
                        change,
                        new_path=aggregate.root / change.new_path.relative_to(old_root),
                    )
                    if change.new_path.is_relative_to(old_root)
                    else change
                    for change in result.path_changes
                ),
            )
        delete_owned_path(old_root, self.work)

    def _split(
        self, dataset: Dataset, *, pack_root: bool | None = None
    ) -> Iterator[tuple[Dataset, NodeExecutor]]:
        """屏障后按顶层目录分单元，根散图为一个单元；仅移动本次副本。"""
        children = natsorted(dataset.root.iterdir(), key=lambda item: item.name)
        directories = [path for path in children if path.is_dir()]
        loose = [path for path in children if not path.is_dir()]
        selections = [[path] for path in directories]
        if loose or not selections:
            selections.insert(0, loose)
        root_has_content_descendants = pack_root is None and any(
            path.is_file() for folder in directories for path in folder.rglob("*")
        )
        for selection in selections:
            self.control.checkpoint()
            executor = self._executor()
            executor.pack_root = (
                not root_has_content_descendants if pack_root is None else pack_root
            )
            target = executor.run_dir / ".work" / "input" / dataset.root.name
            self._mkdir(target)
            selected = [path.relative_to(dataset.root).as_posix() for path in selection]
            origins = {".": dataset.origins["."]}
            archives = {}
            for relative, origin in dataset.origins.items():
                if relative != "." and any(
                    relative == top or relative.startswith(top + "/")
                    for top in selected
                ):
                    origins[relative] = origin
            for relative, members in dataset.archive_origins.items():
                if relative in origins:
                    archives[relative] = members
            for path in selection:
                require_owned_path(path, self.work)
                self.assert_owned()
                with self.control.commit_section():
                    move_no_replace(path, target / path.name)
            yield (
                replace(
                    dataset, root=target, origins=origins, archive_origins=archives
                ),
                executor,
            )
        delete_owned_path(dataset.root, self.work)

    def _local_nodes(
        self,
        pending: Iterator[tuple[Dataset, NodeExecutor]],
        nodes: list[WorkflowNode],
    ) -> Iterator[tuple[Dataset, NodeExecutor]]:
        """保持每本的节点顺序，仅在高清放大前合并相邻漫画。"""
        for node in nodes:
            pending = (
                self._upscale_batches(pending, node)
                if node.kind == "upscale"
                else self._local_node(pending, node)
            )
        yield from pending

    def _local_node(
        self,
        pending: Iterator[tuple[Dataset, NodeExecutor]],
        node: WorkflowNode,
    ) -> Iterator[tuple[Dataset, NodeExecutor]]:
        for dataset, executor in pending:
            yield self._execute(executor, node, dataset), executor

    def _upscale_batches(
        self,
        pending: Iterator[tuple[Dataset, NodeExecutor]],
        node: WorkflowNode,
    ) -> Iterator[tuple[Dataset, NodeExecutor]]:
        """凑够一批就处理，不为凑批提前展开整个漫画库。"""
        group: list[tuple[Dataset, NodeExecutor]] = []
        pages = size = 0
        images = self.config.extensions.all_supported_img
        for dataset, executor in pending:
            self.control.checkpoint()
            for relative in dataset.origins:
                self.control.checkpoint()
                path = dataset.root / relative
                info = path.lstat()
                if stat.S_ISREG(info.st_mode):
                    size += info.st_size
                    pages += path.suffix.lower() in images
            group.append((dataset, executor))
            if (
                pages >= CLI_BATCH_SIZE
                or len(group) >= UPSCALE_WINDOW_UNITS
                or size >= UPSCALE_WINDOW_BYTES
            ):
                yield from self._upscale_group(group, node)
                group.clear()
                pages = size = 0
        if group:
            yield from self._upscale_group(group, node)

    def _upscale_group(
        self, group: list[tuple[Dataset, NodeExecutor]], node: WorkflowNode
    ) -> Iterator[tuple[Dataset, NodeExecutor]]:
        if len(group) == 1:
            dataset, executor = group[0]
            yield self._execute(executor, node, dataset), executor
            return
        template, previous = group[0]
        executor = self._executor()
        executor.pack_root = previous.pack_root
        root = executor.run_dir / ".work" / "input" / template.root.name
        self._mkdir(root)
        merged = replace(
            template,
            root=root,
            origins={".": template.origins["."]},
            source_sizes=self.source_sizes,
            archive_origins={},
        )
        for dataset, _previous in group:
            self._merge(merged, dataset, None)
        following = self._execute(executor, node, merged)
        yield from self._split(following, pack_root=executor.pack_root)

    def run(
        self, definition: WorkflowDefinition, source: Path, manifest: list
    ) -> Dataset:
        input_node = definition.nodes[0]
        output_node = definition.nodes[-1]
        self._state(input_node, "running", "正在检查空间……")
        loader = InputLoader(
            source,
            manifest,
            self.config,
            input_node,
            self.work,
            self.control,
            self.emit,
        )
        ensure_space(
            self.work,
            loader.estimate_space(definition.nodes),
            self.control,
            self.emit,
            input_node.id,
            announce=True,
        )
        root_has_content_descendants = any(
            entry.relative != "."
            and "/" in entry.relative
            and not entry.directory
            and (
                Path(entry.relative).suffix.lower()
                in self.config.extensions.all_supported_img
                or (
                    input_node.params["preserve_whitelist"]
                    and Path(entry.relative).name.lower()
                    in self.config.extensions.misc_whitelist
                )
                or (
                    input_node.params["include_archives"]
                    and Path(entry.relative).suffix.lower()
                    in self.config.extensions.archive
                )
            )
            for entry in manifest
        ) or any(
            not entry.directory
            and Path(entry.relative).suffix.lower() in self.config.extensions.archive
            for entry in manifest
            if input_node.params["include_archives"]
        )

        def initial_units():
            for unit in loader.units:
                self.control.checkpoint()
                executor = self._executor()
                executor.pack_root = not root_has_content_descendants
                target = executor.run_dir / ".work" / "input" / source.name
                self._state(input_node, "running", "正在读取下一组漫画……")
                try:
                    dataset = loader.materialize(unit, target)
                finally:
                    self.source_sizes.update(loader.source_sizes)
                self.source_sizes.update(dataset.source_sizes)
                dataset.source_sizes = self.source_sizes
                self._record(input_node, OperationResult("succeeded"))
                yield dataset, executor
            self._state(input_node, "succeeded", "全部输入单元处理完成")

        pending = initial_units()
        nodes = definition.nodes[1:]
        while nodes:
            barrier_index = next(
                (
                    index
                    for index, node in enumerate(nodes)
                    if node.kind in {"dedupe", "bind"}
                ),
                len(nodes),
            )
            segment = nodes[:barrier_index]
            aggregate = None
            outputs = output_node in segment
            local = segment[:-1] if outputs else segment
            for dataset, executor in self._local_nodes(pending, local):
                if outputs:
                    if aggregate is not None:
                        executor.reserved_output_paths = {
                            path.relative_to(aggregate.root).as_posix().casefold()
                            for path in aggregate.root.rglob("*")
                            if path.is_file()
                        }
                    dataset = self._execute(executor, output_node, dataset)
                if aggregate is None:
                    aggregate = self._aggregate(dataset)
                self._merge(aggregate, dataset, output_node if outputs else None)
            if aggregate is None:
                raise ValueError("输入未产生可处理的数据集")
            for node in segment:
                self._state(node, "succeeded", f"全部单元完成: {node.kind}")
            if barrier_index == len(nodes):
                return aggregate
            barrier = nodes[barrier_index]
            executor = NodeExecutor(self.config, self.run_dir, self.control, self.emit)
            executor.cover_deduplicator = self.cover_deduplicator
            aggregate = self._execute(executor, barrier, aggregate)
            self._state(barrier, "succeeded", f"全局节点完成: {barrier.kind}")
            pending = self._split(aggregate)
            nodes = nodes[barrier_index + 1 :]
        raise ValueError("工作流缺少输出节点")
