"""用户配置目录中的固定模型资产、互斥占用及安全安装。"""

import hashlib
import os
import shutil
import stat
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from koma.config import ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import publish_directory_no_replace
from koma.core.task import Issue, OperationResult, TaskCancelled, TaskControl, TaskEvent
from koma.core.upscale.catalog import Asset, Model, ResourceFile, catalog, relative_path

if TYPE_CHECKING:
    from koma.core.upscale.runtime import CliRuntime

_CLI_RUNTIME_ID = "mangajanai-cli"
_SPACE_RESERVE = 64 * 1024 * 1024
_BLOCK_SIZE = 1024 * 1024
_REDIRECT_HOSTS = {
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}

# 锁归整个进程持有，不绑定 UI/工作线程或某个 ModelStore 实例。
_REFERENCE_GUARD = threading.RLock()
_RETAINED_LOCKS: dict[Path, tuple[int, AbstractContextManager]] = {}


class _LockBusyError(RuntimeError):
    pass


class _RecoveryError(RuntimeError):
    """恢复未完成时，调用者必须保留独占恢复区。"""


@dataclass(frozen=True)
class ModelStatus:
    model_id: str
    revision: str
    state: str
    download_bytes: int
    weight_bytes: int
    runtime_bytes: int
    installed_weight_bytes: int = 0
    installed_runtime_bytes: int = 0
    message: str = ""


class _OfficialRedirectHandler(urllib.request.HTTPRedirectHandler):
    """只接受固定 GitHub 发布包所需的 HTTPS 重定向目标。"""

    def redirect_request(self, req, fp, code, message, headers, new_url):
        parsed = urlsplit(new_url)
        if parsed.scheme != "https" or parsed.hostname not in _REDIRECT_HOSTS:
            raise urllib.error.HTTPError(
                new_url, code, "拒绝非官方 HTTPS 下载重定向", headers, fp
            )
        return super().redirect_request(req, fp, code, message, headers, new_url)


def _open_official_url(url: str, timeout: float):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "github.com":
        raise ValueError("模型下载只允许固定 GitHub HTTPS 发布地址")
    opener = urllib.request.build_opener(_OfficialRedirectHandler())
    return opener.open(url, timeout=timeout)


def _path_has_link(path: Path) -> Path | None:
    """返回路径链中首个链接或 junction；不存在的组件由后续创建。"""
    path = Path(os.path.abspath(path))
    for ancestor in reversed((path, *path.parents)):
        if ancestor.is_symlink() or ancestor.is_junction():
            return ancestor
    return None


def _ensure_plain_path(path: Path, *, directory: bool = False) -> None:
    path = Path(os.path.abspath(path))
    link = _path_has_link(path)
    if link is not None:
        raise ValueError(f"模型库路径不能经过链接或 junction：{link}")
    if os.path.lexists(path):
        info = path.lstat()
        if directory and not stat.S_ISDIR(info.st_mode):
            raise OSError(f"模型库目录不是普通目录：{path}")
        if not directory and not stat.S_ISREG(info.st_mode):
            raise OSError(f"模型库对象不是普通文件：{path}")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def storage_id(model: Model) -> str:
    """逻辑变体共用包目录，未分组模型仍使用自身 ID。"""
    return model.package_id or model.id


class ModelStore:
    """按文件名接纳用户权重，只有内置下载使用官方校验值。"""

    def __init__(
        self,
        config_dir: Path,
        *,
        catalog_loader: Callable[[], Mapping[str, Model]] = catalog,
        open_url: Callable = _open_official_url,
        archive_factory: Callable[[], ArchiveHandler] | None = None,
        platform_check: Callable[[Model], bool] | None = None,
        runtime_check: Callable[[Model], bool] | None = None,
    ) -> None:
        self.config_dir = Path(config_dir).resolve()
        self.models_dir = (self.config_dir / "models").resolve()
        self.root = self.models_dir / "upscale"
        # 按实际模型库隔离临时资源和共享锁，不受配置入口或版本目录影响。
        key = hashlib.sha256(
            os.path.normcase(str(self.models_dir)).encode()
        ).hexdigest()[:24]
        self.cache_root = Path(tempfile.gettempdir()) / "koma" / "upscale" / key
        self.downloads_root = self.cache_root / "downloads"
        # 发布暂存必须与模型同卷；迁移标记是持久状态，不属于下载缓存。
        self.staging_root = self.root / ".staging"
        self.locks_root = self.cache_root / ".locks"
        self.migrations_root = self.root / ".migrations"
        self._catalog_loader = catalog_loader
        self._open_url = open_url
        self._archive_factory = archive_factory or (
            lambda: ArchiveHandler(ExtensionsConfig())
        )
        self._platform_check = platform_check or (
            lambda model: model.supports_platform()
        )
        self._runtime_check = runtime_check or self._default_runtime_check
        self._guard = threading.RLock()
        self._states: dict[str, tuple[str, str]] = {}
        self._legacy_markers_imported = False
        self._cli_runtime = None

    @property
    def cli_runtime(self) -> "CliRuntime":
        """共享 GPU 组件不属于任一模型目录，也不影响 CPU 就绪状态。"""
        if self._cli_runtime is None:
            from koma.core.upscale.runtime import CliRuntime

            self._cli_runtime = CliRuntime(self.config_dir)
        return self._cli_runtime

    def catalog(self) -> Mapping[str, Model]:
        """Return a read-only snapshot of the injected model catalog."""
        return MappingProxyType(dict(self._catalog_loader()))

    @staticmethod
    def _default_runtime_check(model: Model) -> bool:
        if model.runtime != "onnx":
            return True
        try:
            import onnxruntime

            return bool(
                set(onnxruntime.get_available_providers())
                & {
                    "CPUExecutionProvider",
                    "DmlExecutionProvider",
                    "CoreMLExecutionProvider",
                    "CUDAExecutionProvider",
                }
            )
        except (ImportError, OSError):
            return False

    def _model(self, model_id: str) -> Model:
        try:
            return self._catalog_loader()[model_id]
        except KeyError as error:
            raise ValueError(f"未知高清化模型：{model_id}") from error

    def _management_models(self, model_id: str) -> tuple[Model, ...]:
        models = self.catalog()
        model = self._model(model_id)
        if not model.package_id:
            return (model,)
        return tuple(
            member
            for member in models.values()
            if member.package_id == model.package_id
        )

    @contextmanager
    def _management_lock(
        self, models: tuple[Model, ...]
    ) -> Generator[None, None, None]:
        # 先取得全部锁再接触安装目录，避免操作一半才发现另一成员忙碌。
        with ExitStack() as stack:
            for model in sorted(models, key=lambda member: member.id):
                if self._is_retained(model.id):
                    raise _LockBusyError(f"模型 {model.id} 正在本进程中使用")
                stack.enter_context(self._model_lock(model.id))
            yield

    @staticmethod
    def _package_assets(models: tuple[Model, ...]) -> tuple[Asset, ...]:
        assets: dict[str, Asset] = {}
        for model in models:
            for asset in model.assets:
                previous = assets.get(asset.url)
                if previous is None:
                    assets[asset.url] = asset
                    continue
                if (previous.size_bytes, previous.sha256, previous.format) != (
                    asset.size_bytes,
                    asset.sha256,
                    asset.format,
                ):
                    raise ValueError("同一官方模型包的大小、哈希或格式不一致")
                members = {member.path: member for member in previous.files}
                for member in asset.files:
                    if member.path in members and members[member.path] != member:
                        raise ValueError(f"共享模型成员清单不一致：{member.path}")
                    members[member.path] = member
                assets[asset.url] = replace(previous, files=tuple(members.values()))
        return tuple(assets.values())

    def model_path(self, model_id: str, create: bool = False) -> Path:
        """返回安全的模型目录；打开文件夹时可显式创建。"""
        model = self._model(model_id)
        name = relative_path(storage_id(model))
        if "/" in name:
            raise ValueError("模型 ID 必须是单层目录名")
        path = self.root / name
        _ensure_plain_path(path, directory=True)
        if create:
            models = self._management_models(model_id)
            with self._management_lock(models):
                self._migrate_split_layout(models)
                for member in models:
                    self._migrate_legacy(member)
                _ensure_plain_path(path, directory=True)
                path.mkdir(parents=True, exist_ok=True)
        return path

    def _ensure_layout(self) -> None:
        for directory in (
            self.root,
            self.cache_root,
            self.downloads_root,
            self.staging_root,
            self.locks_root,
        ):
            _ensure_plain_path(directory, directory=True)
            directory.mkdir(parents=True, exist_ok=True)
        if not self._legacy_markers_imported:
            # 只迁移旧版受管标记，不移动旧模型，避免升级后复活已删除的安装。
            previous = self.config_dir / "cache" / "upscale" / ".migrations"
            _ensure_plain_path(previous, directory=True)
            if previous.exists():
                for model in self.catalog().values():
                    marker = previous / relative_path(model.id)
                    _ensure_plain_path(marker)
                    if marker.is_file():
                        self._record_migration(model)
            self._legacy_markers_imported = True

    @contextmanager
    def _model_lock(
        self, model_id: str, *, blocking: bool = False
    ) -> Generator[None, None, None]:
        self._ensure_layout()
        lock_path = self.locks_root / f"{model_id}.lock"
        _ensure_plain_path(lock_path)
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            locked = False
            try:
                if os.name == "nt":
                    import msvcrt

                    mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
                    try:
                        msvcrt.locking(stream.fileno(), mode, 1)
                    except OSError as error:
                        raise _LockBusyError(
                            f"模型 {model_id} 正被另一个 Koma 实例占用"
                        ) from error
                    locked = True
                else:
                    import fcntl

                    mode = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                    try:
                        fcntl.flock(stream.fileno(), mode)
                    except OSError as error:
                        raise _LockBusyError(
                            f"模型 {model_id} 正被另一个 Koma 实例占用"
                        ) from error
                    locked = True
                yield
            finally:
                if locked:
                    stream.seek(0)
                    if os.name == "nt":
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _expected_files(self, model: Model) -> Iterator[tuple[ResourceFile, Path, str]]:
        seen: set[str] = set()
        base = self.model_path(model.id)
        for asset in model.assets:
            for member in asset.files:
                relative = model.install_path(member.path)
                if relative.casefold() in seen:
                    raise ValueError(f"固定模型清单有重叠安装路径：{relative}")
                seen.add(relative.casefold())
                package_root = (
                    base / model.archive_prefix if model.archive_prefix else None
                )
                package_path = base / Path(*relative_path(member.path).split("/"))
                flat_path = base / Path(*relative.split("/"))
                path = (
                    package_path
                    if package_root is not None and package_root.is_dir()
                    else flat_path
                )
                yield member, path, member.role

    def _legacy_sources(self, model: Model) -> tuple[Path, ...]:
        revision = relative_path(model.revision)
        if "/" in revision:
            raise ValueError("旧资源修订必须是单层目录名")
        legacy = self.config_dir / "upscale"
        return tuple(
            legacy / kind / model.id / revision for kind in ("models", "runtimes")
        )

    def _tree_snapshot(self, source: Path) -> dict[str, tuple[int, ...]]:
        """记录完整树（含空目录），拒绝链接、特殊文件和不可读的子树。"""
        snapshot: dict[str, tuple[int, ...]] = {}

        def record(path: Path, *, directory: bool = False) -> None:
            _ensure_plain_path(path, directory=directory)
            info = path.stat()
            snapshot[path.relative_to(source).as_posix()] = (
                info.st_mode,
                info.st_size,
                info.st_mtime_ns,
                info.st_dev,
                info.st_ino,
            )

        def fail(error: OSError) -> None:
            raise error

        record(source, directory=True)
        for current, directories, files in os.walk(
            source, followlinks=False, onerror=fail
        ):
            directory = Path(current)
            for name in directories:
                record(directory / name, directory=True)
            for name in files:
                record(directory / name)
        return snapshot

    def _copy_model_trees(
        self,
        sources: tuple[Path, ...],
        staged: Path,
        control: TaskControl | None,
    ) -> dict[Path, dict[str, tuple[int, ...]]]:
        snapshots = {source: self._tree_snapshot(source) for source in sources}
        destinations = {"": staged}
        for source, snapshot in snapshots.items():
            for relative in sorted(snapshot, key=lambda name: (name.count("/"), name)):
                if relative == ".":
                    continue
                if control is not None:
                    control.checkpoint()
                original = source / relative
                is_directory = stat.S_ISDIR(snapshot[relative][0])
                key = relative.casefold()
                existing = destinations.get(key)
                if existing is not None:
                    if is_directory and existing.is_dir():
                        continue
                    if (
                        not is_directory
                        and existing.is_file()
                        and original.stat().st_size == existing.stat().st_size
                        and _sha256_file(original) == _sha256_file(existing)
                    ):
                        continue
                    raise RuntimeError(
                        f"模型目录路径冲突，不能合并：{original}；{existing}"
                    )
                parent = Path(relative).parent.as_posix()
                destination = (
                    destinations["" if parent == "." else parent.casefold()]
                    / original.name
                )
                if is_directory:
                    destination.mkdir()
                else:
                    shutil.copy2(original, destination)
                destinations[key] = destination
        self._validate_snapshots(snapshots)
        return snapshots

    def _validate_snapshots(
        self, snapshots: dict[Path, dict[str, tuple[int, ...]]]
    ) -> None:
        for source, snapshot in snapshots.items():
            if self._tree_snapshot(source) != snapshot:
                raise RuntimeError(f"迁移期间模型目录发生变化，原目录已保留：{source}")

    def _migrate_split_layout(
        self, models: tuple[Model, ...], control: TaskControl | None = None
    ) -> None:
        """持有全组锁时，将旧变体目录事务合并到包目录。"""
        if not models[0].package_id:
            return
        target = self.model_path(models[0].id)
        obsolete = []
        for model in models:
            name = relative_path(model.id)
            if "/" in name:
                raise ValueError("模型 ID 必须是单层目录名")
            source = self.root / name
            _ensure_plain_path(source, directory=True)
            if source != target and source.exists():
                obsolete.append(source)
        if not obsolete:
            return
        sources = tuple(([target] if target.exists() else []) + obsolete)
        work = Path(tempfile.mkdtemp(prefix="merge-models-", dir=self.staging_root))
        staged = work / "model"
        staged.mkdir()
        preserve_work = False
        try:
            snapshots = self._copy_model_trees(sources, staged, control)
            if control is not None:
                control.checkpoint()
            self._publish_models(
                models,
                {storage_id(models[0]): staged},
                work,
                control,
                obsolete=tuple(obsolete),
                require_ready=False,
                snapshots=snapshots,
            )
        except _RecoveryError:
            preserve_work = True
            raise
        except TaskCancelled:
            raise
        except Exception as error:
            raise RuntimeError(f"模型目录合并失败，原目录已保留：{error}") from error
        finally:
            if not preserve_work:
                shutil.rmtree(work, ignore_errors=True)

    def _migrate_legacy(self, model: Model, control: TaskControl | None = None) -> None:
        """仅向不存在的目标复制旧安装；旧目录始终保留，失败不丢数据。"""
        target = self.model_path(model.id)
        marker = self.migrations_root / model.id
        _ensure_plain_path(marker)
        if marker.exists():
            return
        if target.exists():
            return
        sources = self._legacy_sources(model)
        for source in sources:
            _ensure_plain_path(source, directory=True)
        if not any(source.exists() for source in sources):
            return
        work = Path(
            tempfile.mkdtemp(prefix=f"migrate-{model.id}-", dir=self.staging_root)
        )
        staged = work / "model"
        staged.mkdir()
        try:
            for source in sources:
                if control is not None:
                    control.checkpoint()
                if not source.exists():
                    continue
                for current, directories, files in os.walk(source, followlinks=False):
                    for name in directories:
                        _ensure_plain_path(Path(current) / name, directory=True)
                    for name in files:
                        original = Path(current) / name
                        if control is not None:
                            control.checkpoint()
                        _ensure_plain_path(original)
                        destination = staged / original.relative_to(source)
                        if destination.exists():
                            raise RuntimeError(
                                f"旧模型与运行组件路径冲突，原目录已保留：{original}"
                            )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        before = original.stat()
                        shutil.copy2(original, destination)
                        after = original.stat()
                        if (before.st_size, before.st_mtime_ns) != (
                            after.st_size,
                            after.st_mtime_ns,
                        ):
                            raise RuntimeError(
                                f"迁移期间旧文件发生变化，原目录已保留：{original}"
                            )
            if control is not None:
                control.checkpoint()
            publish_directory_no_replace(staged, target)
            self._record_migration(model)
        except TaskCancelled:
            raise
        except Exception as error:
            raise RuntimeError(f"旧模型迁移失败，原目录未修改：{error}") from error
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _record_migration(self, model: Model) -> None:
        _ensure_plain_path(self.migrations_root, directory=True)
        self.migrations_root.mkdir(parents=True, exist_ok=True)
        marker = self.migrations_root / model.id
        _ensure_plain_path(marker)
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            _ensure_plain_path(marker)

    @staticmethod
    def _weight_paths(model: Model, ids: set[str]) -> set[str]:
        paths = {weight.path for weight in model.weights if weight.id in ids}
        if model.runtime == "ncnn":
            paths |= {
                path.removesuffix(".bin") + ".param"
                for path in paths
                if path.endswith(".bin")
            }
        return paths

    def _inspect(self, model: Model) -> tuple[str, int, int, str, bool]:
        directory = self.model_path(model.id)
        legacy = None
        if not directory.exists():
            marker = self.migrations_root / model.id
            _ensure_plain_path(marker)
            sources = self._legacy_sources(model)
            for source in sources:
                _ensure_plain_path(source, directory=True)
            if not marker.exists() and any(source.exists() for source in sources):
                legacy = sources
            else:
                return "not_installed", 0, 0, "尚未安装", False
        weight_size = runtime_size = 0
        missing = []
        # 旧版仅提取默认权重。降噪文件按所选等级在推理前成对校验。
        denoise_paths = self._weight_paths(
            model, {weight.id for weight in model.weights if weight.denoise_level != -1}
        )
        missing_denoise = False
        for member, path, _ in self._expected_files(model):
            if member.role not in {"weight", "runtime"}:
                continue
            relative = path.relative_to(directory)
            if legacy is not None:
                path = legacy[1 if member.role == "runtime" else 0] / relative
            _ensure_plain_path(path)
            size = path.stat().st_size if path.is_file() else 0
            if not size:
                if model.install_path(member.path) in denoise_paths:
                    missing_denoise = True
                else:
                    missing.append(str(relative))
            elif member.role == "runtime":
                runtime_size += size
            else:
                weight_size += size
        note = ""
        if legacy is not None:
            note = "；旧安装将在使用前安全迁移，原目录保留"
        elif any(source.exists() for source in self._legacy_sources(model)):
            note = "；与旧安装目录并存，旧目录保留且不会覆盖当前模型"
        if missing:
            return (
                "broken",
                weight_size,
                runtime_size,
                "缺少非空模型文件：" + "、".join(missing) + note,
                True,
            )
        if missing_denoise:
            message = "默认权重齐备，部分降噪文件缺失；如需降噪请重新安装模型" + note
            return "ready", weight_size, runtime_size, message, True
        message = "模型文件齐备（按文件名使用本地权重）" + note
        return "ready", weight_size, runtime_size, message, True

    def status(self, model_id: str) -> ModelStatus:
        model = self._model(model_id)
        download_bytes = model.download_bytes
        weight_bytes = model.weight_bytes
        runtime_bytes = model.runtime_bytes
        try:
            _ensure_plain_path(self.root, directory=True)
        except (OSError, ValueError) as error:
            return ModelStatus(
                model_id,
                model.revision,
                "failed",
                download_bytes,
                weight_bytes,
                runtime_bytes,
                message=str(error),
            )
        with self._guard:
            local_state = self._states.get(model_id)
        active = self._is_retained(model_id)
        if local_state and not (model.package_id and local_state[0] == "failed"):
            name, message = local_state
            try:
                installed = self._inspect(model) if self.root.exists() else None
            except (OSError, ValueError):
                installed = None
            if name == "failed" and installed and installed[0] == "ready":
                with self._guard:
                    if self._states.get(model_id) == local_state:
                        self._states.pop(model_id, None)
            else:
                iw, ir = (installed[1], installed[2]) if installed else (0, 0)
                return ModelStatus(
                    model_id,
                    model.revision,
                    name,
                    download_bytes,
                    weight_bytes,
                    runtime_bytes,
                    iw,
                    ir,
                    message,
                )
        if active:
            state, message = "in_use", "模型正在本进程中使用"
            try:
                _, iw, ir, _, _ = self._inspect(model)
            except (OSError, ValueError):
                iw = ir = 0
            return ModelStatus(
                model_id,
                model.revision,
                state,
                download_bytes,
                weight_bytes,
                runtime_bytes,
                iw,
                ir,
                message,
            )
        try:
            models = self._management_models(model_id)
            with self._management_lock(models):
                self._migrate_split_layout(models)
                state, iw, ir, message, _ = self._inspect(model)
        except _LockBusyError:
            try:
                _, iw, ir, _, _ = self._inspect(model)
            except (OSError, ValueError):
                iw = ir = 0
            return ModelStatus(
                model_id,
                model.revision,
                "in_use",
                download_bytes,
                weight_bytes,
                runtime_bytes,
                iw,
                ir,
                "模型正在另一个 Koma 实例中使用或安装",
            )
        except (OSError, ValueError, RuntimeError) as error:
            return ModelStatus(
                model_id,
                model.revision,
                "broken",
                download_bytes,
                weight_bytes,
                runtime_bytes,
                message=str(error),
            )
        if not self._platform_check(model):
            state, message = "unsupported", "固定模型不支持当前运行平台"
        elif state == "ready" and not self._runtime_check(model):
            state, message = "unsupported", "当前环境没有可用的固定推理运行时"
        return ModelStatus(
            model_id,
            model.revision,
            state,
            download_bytes,
            weight_bytes,
            runtime_bytes,
            iw,
            ir,
            message,
        )

    @staticmethod
    def _emit(
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        model: Model,
        message: str,
        current: int = 0,
        total: int | None = None,
        *,
        kind: str = "progress",
    ) -> None:
        emit(
            TaskEvent(
                control.task_id,
                None,
                kind,
                message,
                current,
                total,
                {"model_id": model.id, "revision": model.revision},
            )
        )

    def _check_space(self, model: Model, *, installed_bytes: int | None = None) -> None:
        required = (
            model.download_bytes
            + model.model_bytes
            + (model.model_bytes if installed_bytes is None else installed_bytes)
            + _SPACE_RESERVE
        )
        ancestor = self.root
        while not ancestor.exists():
            if ancestor.parent == ancestor:
                raise FileNotFoundError(f"模型库目标卷不存在：{self.root}")
            ancestor = ancestor.parent
        free = shutil.disk_usage(ancestor).free
        if free < required:
            raise OSError(
                f"模型库空间不足：需要约 {required} 字节（含安全余量），"
                f"可用 {free} 字节；目标 {self.root}"
            )
        if shutil.disk_usage(self.staging_root).free < required:
            raise OSError(
                f"系统临时目录空间不足：需要约 {required} 字节；{self.staging_root}"
            )

    def _download(
        self,
        asset: Asset,
        destination: Path,
        model: Model,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        asset_index: int,
    ) -> None:
        _ensure_plain_path(destination.parent, directory=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _ensure_plain_path(destination)
        if os.path.lexists(destination):
            destination.unlink()
        digest = hashlib.sha256()
        received = 0
        response = self._open_url(asset.url, 30.0)
        with response, destination.open("xb") as output:
            final_url = response.geturl() if hasattr(response, "geturl") else asset.url
            final = urlsplit(final_url)
            if final.scheme != "https" or final.hostname not in _REDIRECT_HOSTS:
                raise ValueError("模型下载重定向目标不是获准的 HTTPS 发布源")
            status = getattr(response, "status", 200)
            if status != 200:
                raise OSError(f"模型下载 HTTP 状态异常：{status}")
            while True:
                control.checkpoint()
                block = response.read(_BLOCK_SIZE)
                if not block:
                    break
                received += len(block)
                if received > asset.size_bytes:
                    raise ValueError("模型下载大小超过固定资产清单")
                output.write(block)
                digest.update(block)
                self._emit(
                    control,
                    emit,
                    model,
                    f"下载 {model.display_name}：{received:,}/{asset.size_bytes:,} 字节",
                    received,
                    asset.size_bytes,
                    kind="download",
                )
            output.flush()
            os.fsync(output.fileno())
        control.checkpoint()
        if received != asset.size_bytes:
            raise ValueError(
                f"模型包大小不符：收到 {received} 字节，预期 {asset.size_bytes} 字节"
            )
        if digest.hexdigest() != asset.sha256:
            raise ValueError("模型包 SHA-256 校验失败")
        self._emit(
            control,
            emit,
            model,
            f"模型包 {asset_index + 1}/{len(model.assets)} 校验通过",
            asset_index + 1,
            len(model.assets),
        )

    def install(
        self,
        model_id: str,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        *,
        force: bool = False,
    ) -> OperationResult:
        models = self._management_models(model_id)
        try:
            control.checkpoint()
            for model in models:
                if not self._platform_check(model):
                    raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
                if not self._runtime_check(model):
                    raise RuntimeError(f"{model.display_name} 的推理运行时不可用")
            if (
                any(model.runtime == "onnx" for model in models)
                and self.cli_runtime.supported
            ):
                runtime_result = self.cli_runtime.install(control, emit)
                if runtime_result.status != "succeeded":
                    return runtime_result
            with self._management_lock(models):
                self._migrate_split_layout(models, control)
                for model in models:
                    self._migrate_legacy(model, control)
                pending = tuple(
                    model
                    for model in models
                    if force or self._inspect(model)[0] != "ready"
                )
                if not pending:
                    for model in models:
                        self._set_state(model.id, None)
                    return OperationResult("succeeded", stats={"already_ready": 1})
                if not force and len(pending) == len(models):
                    for model in pending:
                        directory = self.model_path(model.id)
                        if self._inspect(model)[0] != "not_installed" and (
                            not directory.exists() or any(directory.iterdir())
                        ):
                            raise RuntimeError(
                                f"{model.display_name} 已有不完整的模型目录；为保护自定义文件，"
                                "请先明确删除该模型组，再下载安装"
                            )
                assets = self._package_assets(pending)
                download_model = replace(models[0], assets=assets)
                handler = self._archive_factory()
                if (
                    any(asset.format == "7z" for asset in assets)
                    and not handler.seven_zip
                ):
                    raise RuntimeError(
                        "此模型需要 7-Zip 解压；当前环境未安装可用的 7-Zip"
                    )
                self._check_space(
                    download_model,
                    installed_bytes=sum(model.model_bytes for model in pending),
                )
                for model in models:
                    self._set_state(model.id, ("downloading", "正在下载并校验固定资源"))
                self._install_locked(
                    models, pending, download_model, handler, control, emit, force=force
                )
            for model in models:
                self._set_state(model.id, None)
            return OperationResult(
                "succeeded",
                stats={
                    "downloaded_bytes": download_model.download_bytes,
                    "installed_weight_bytes": sum(
                        model.weight_bytes for model in pending
                    ),
                    "installed_runtime_bytes": sum(
                        model.runtime_bytes for model in pending
                    ),
                },
            )
        except (TaskCancelled, _LockBusyError) as error:
            for model in models:
                self._set_state(model.id, None)
            if isinstance(error, TaskCancelled):
                return OperationResult("cancelled")
            return OperationResult("failed", (Issue(None, str(error)),))
        except Exception as error:
            for model in models:
                try:
                    ready = self._inspect(model)[0] == "ready"
                except (OSError, ValueError):
                    ready = False
                self._set_state(model.id, None if ready else ("failed", str(error)))
            return OperationResult("failed", (Issue(None, str(error)),))

    def _install_locked(
        self,
        models: tuple[Model, ...],
        pending: tuple[Model, ...],
        download_model: Model,
        handler: ArchiveHandler,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        *,
        force: bool,
    ) -> None:
        work = Path(
            tempfile.mkdtemp(prefix=f"{download_model.id}-", dir=self.staging_root)
        )
        preserve_work = False
        download_work = None
        try:
            download_work = Path(
                tempfile.mkdtemp(prefix="install-", dir=self.downloads_root)
            )
            staged = work / "model"
            staged.mkdir()
            target = self.model_path(models[0].id)
            snapshots = (
                self._copy_model_trees((target,), staged, control)
                if not force and target.exists()
                else {}
            )
            locations = {
                name.casefold(): staged / name for name in self._tree_snapshot(staged)
            }
            locations[""] = staged
            # 计数及校验单位是唯一安装目标，不是引用同一 LICENSE 的逻辑模型数。
            members: dict[str, tuple[Model, Asset, ResourceFile, str]] = {}
            for model in pending:
                for asset in model.assets:
                    for member in asset.files:
                        if member.role == "ignored":
                            continue
                        relative = model.install_path(member.path)
                        key = relative.casefold()
                        previous = members.get(key)
                        if previous is not None:
                            old = previous[2]
                            if (old.size_bytes, old.sha256, old.role) != (
                                member.size_bytes,
                                member.sha256,
                                member.role,
                            ):
                                raise ValueError(f"共享模型成员目标冲突：{relative}")
                        else:
                            members[key] = model, asset, member, relative
            completed = 0
            for index, asset in enumerate(download_model.assets):
                control.checkpoint()
                part = download_work / f"{index}.part.{asset.format}"
                self._download(asset, part, download_model, control, emit, index)
                for model in models:
                    self._set_state(
                        model.id, ("verifying", "正在安全解压并校验模型成员")
                    )
                extract_root = download_work / f"extract-{index}"
                extraction = handler.extract(
                    part, extract_root, unwrap_single_directory=False, control=control
                )
                try:
                    member_paths = {
                        name.replace("\\", "/"): path
                        for name, path in extraction.members.items()
                    }
                    for key, (model, source_asset, member, relative) in members.items():
                        if source_asset.url != asset.url:
                            continue
                        control.checkpoint()
                        source = member_paths.get(member.path)
                        if source is None:
                            raise ValueError(f"固定模型包缺少允许成员：{member.path}")
                        _ensure_plain_path(source)
                        if not Path(os.path.abspath(source)).is_relative_to(
                            extract_root
                        ):
                            raise ValueError(f"模型解压成员越出暂存目录：{member.path}")
                        if (
                            not source.is_file()
                            or source.stat().st_size != member.size_bytes
                        ):
                            raise ValueError(f"模型成员大小不符：{member.path}")
                        if _sha256_file(source) != member.sha256:
                            raise ValueError(
                                f"模型成员 SHA-256 校验失败：{member.path}"
                            )
                        parent = staged
                        parts = relative.split("/")
                        for depth, name in enumerate(parts[:-1], 1):
                            parent_key = "/".join(parts[:depth]).casefold()
                            directory = locations.get(parent_key)
                            if directory is None:
                                directory = parent / name
                                directory.mkdir()
                                locations[parent_key] = directory
                            _ensure_plain_path(directory, directory=True)
                            parent = directory
                        destination = locations.get(key, parent / parts[-1])
                        _ensure_plain_path(destination)
                        if destination.exists():
                            if (
                                destination.stat().st_size != member.size_bytes
                                or _sha256_file(destination) != member.sha256
                            ):
                                raise RuntimeError(
                                    f"模型目录路径冲突，不能覆盖自定义文件：{destination}"
                                )
                        else:
                            shutil.move(str(source), destination)
                        locations[key] = destination
                        completed += 1
                        self._emit(
                            control,
                            emit,
                            model,
                            f"已校验模型成员：{member.path}",
                            current=completed,
                            total=len(members),
                        )
                finally:
                    shutil.rmtree(extract_root, ignore_errors=True)
                part.unlink(missing_ok=True)
            if completed != len(members):
                raise ValueError("模型包未提供全部固定清单成员")
            control.checkpoint()
            for model in models:
                self._set_state(model.id, ("verifying", "正在发布已校验的模型目录"))
            try:
                self._publish_models(
                    models,
                    {storage_id(models[0]): staged},
                    work,
                    control,
                    snapshots=snapshots,
                )
            except _RecoveryError:
                preserve_work = True
                raise
        finally:
            if download_work is not None:
                shutil.rmtree(download_work, ignore_errors=True)
            if not preserve_work:
                shutil.rmtree(work, ignore_errors=True)

    def _publish_models(
        self,
        models: tuple[Model, ...],
        staged: dict[str, Path],
        work: Path,
        control: TaskControl | None,
        *,
        obsolete: tuple[Path, ...] = (),
        require_ready: bool = True,
        snapshots: dict[Path, dict[str, tuple[int, ...]]] | None = None,
    ) -> None:
        targets = {storage_id(model): self.model_path(model.id) for model in models}
        originals = tuple(dict.fromkeys((*targets.values(), *obsolete)))
        for target in originals:
            self._check_managed_tree(target)
        backups: list[tuple[Path, Path]] = []
        published: list[str] = []
        markers: list[Path] = []
        with control.commit_section() if control is not None else nullcontext():
            try:
                if snapshots:
                    self._validate_snapshots(snapshots)
                for index, target in enumerate(originals):
                    if target.exists():
                        backup = work / f"backup-{index}"
                        publish_directory_no_replace(target, backup)
                        backups.append((target, backup))
                for key, directory in staged.items():
                    publish_directory_no_replace(directory, targets[key])
                    published.append(key)
                for model in models:
                    if require_ready and storage_id(model) in staged:
                        state, _, _, message, _ = self._inspect(model)
                        if state != "ready":
                            raise RuntimeError(f"发布后模型完整性检查失败：{message}")
                    if any(source.exists() for source in self._legacy_sources(model)):
                        marker = self.migrations_root / model.id
                        if not marker.exists():
                            markers.append(marker)
                        self._record_migration(model)
            except Exception as error:
                recovery_errors = []
                for key in reversed(published):
                    try:
                        publish_directory_no_replace(
                            targets[key], work / f"failed-{key}"
                        )
                    except Exception as recovery_error:
                        recovery_errors.append(str(recovery_error))
                for target, backup in reversed(backups):
                    try:
                        publish_directory_no_replace(backup, target)
                    except Exception as recovery_error:
                        recovery_errors.append(str(recovery_error))
                for marker in markers:
                    try:
                        marker.unlink(missing_ok=True)
                    except Exception as recovery_error:
                        recovery_errors.append(str(recovery_error))
                if recovery_errors:
                    raise _RecoveryError(
                        f"{error}；回滚失败，恢复区保留于 {work}："
                        + "；".join(recovery_errors)
                    ) from error
                raise

    def _check_managed_tree(self, path: Path) -> None:
        path = Path(os.path.abspath(path))
        if path in {self.root, self.cache_root} or not any(
            path.is_relative_to(root) for root in (self.root, self.cache_root)
        ):
            raise ValueError(f"拒绝清理受管目录外路径：{path}")
        _ensure_plain_path(path, directory=True)
        if not path.exists():
            return
        for current, directories, files in os.walk(path, followlinks=False):
            for name in (*directories, *files):
                child = Path(current) / name
                link = _path_has_link(child)
                if link is not None:
                    raise ValueError(f"拒绝删除包含链接的模型目录：{link}")

    def _remove_managed_tree(self, path: Path) -> None:
        self._check_managed_tree(path)
        if not path.exists():
            return
        shutil.rmtree(path)

    def remove(
        self,
        model_id: str,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ) -> OperationResult:
        models = self._management_models(model_id)
        work = None
        preserve_work = False
        try:
            control.checkpoint()
            with self._management_lock(models):
                self._migrate_split_layout(models, control)
                control.checkpoint()
                paths = {self.model_path(model.id) for model in models}
                for path in paths:
                    self._check_managed_tree(path)
                count = sum(path.exists() for path in paths)
                work = Path(tempfile.mkdtemp(prefix="remove-", dir=self.staging_root))
                for model in models:
                    self._set_state(model.id, ("verifying", "正在删除固定模型文件"))
                try:
                    self._publish_models(models, {}, work, control)
                except _RecoveryError:
                    preserve_work = True
                    raise
                # 全组已无覆盖移出；清理失败时保留剩余恢复区，不再回滚部分删除的数据。
                try:
                    self._remove_managed_tree(work)
                except Exception as error:
                    preserve_work = True
                    raise RuntimeError(
                        f"模型已移出，但清理失败；恢复区保留于 {work}：{error}"
                    ) from error
                for model in models:
                    self._emit(control, emit, model, f"已删除 {model.display_name}")
            for model in models:
                self._set_state(model.id, None)
            return OperationResult(
                "succeeded",
                stats={"removed": count} if count else {"already_removed": 1},
            )
        except (TaskCancelled, _LockBusyError) as error:
            for model in models:
                self._set_state(model.id, None)
            if isinstance(error, TaskCancelled):
                return OperationResult("cancelled")
            return OperationResult("failed", (Issue(None, str(error)),))
        except Exception as error:
            for model in models:
                self._set_state(model.id, ("failed", str(error)))
            return OperationResult("failed", (Issue(None, str(error)),))
        finally:
            if work is not None and not preserve_work:
                shutil.rmtree(work, ignore_errors=True)

    def _is_retained(self, lock_id: str) -> bool:
        with _REFERENCE_GUARD:
            return self.locks_root / f"{lock_id}.lock" in _RETAINED_LOCKS

    @contextmanager
    def _retain_lock(self, lock_id: str) -> Generator[None, None, None]:
        key = self.locks_root / f"{lock_id}.lock"
        with _REFERENCE_GUARD:
            if key in _RETAINED_LOCKS:
                count, lock = _RETAINED_LOCKS[key]
            else:
                lock = self._model_lock(lock_id)
                lock.__enter__()
                count = 0
            _RETAINED_LOCKS[key] = (count + 1, lock)
        try:
            yield
        finally:
            with _REFERENCE_GUARD:
                count, lock = _RETAINED_LOCKS[key]
                if count == 1:
                    try:
                        lock.__exit__(None, None, None)
                    finally:
                        del _RETAINED_LOCKS[key]
                else:
                    _RETAINED_LOCKS[key] = (count - 1, lock)

    @contextmanager
    def lease(
        self, model_ids: tuple[str, ...], *, include_cli: bool = False
    ) -> Generator[None, None, None]:
        """排队时持有模型锁；可能走 DirectML 时也占用共享 CLI 组件。"""
        unique = tuple(sorted(set(model_ids)))
        models = {model_id: self._model(model_id) for model_id in unique}
        groups = {
            storage_id(model): self._management_models(model.id)
            for model in models.values()
        }
        lock_ids = {member.id for group in groups.values() for member in group}
        if include_cli and any(model.runtime == "onnx" for model in models.values()):
            lock_ids.add(_CLI_RUNTIME_ID)
        with ExitStack() as stack:
            for model_id in sorted(lock_ids):
                stack.enter_context(self._retain_lock(model_id))
            for group in groups.values():
                self._migrate_split_layout(group)
                for model in group:
                    self._migrate_legacy(model)
            for model_id in unique:
                model = models[model_id]
                state, _, _, message, _ = self._inspect(model)
                if state != "ready":
                    raise RuntimeError(f"模型 {model.display_name} 未就绪：{message}")
                if not self._platform_check(model) or not self._runtime_check(model):
                    raise RuntimeError(f"模型 {model.display_name} 不支持当前运行环境")
            yield

    @contextmanager
    def retain_cache(self, path: Path) -> Generator[None, None, None]:
        """固定窗口和排队导出持有缓存引用，最后释放前禁止任何实例清理。"""
        path = Path(os.path.abspath(path))
        if path == self.cache_root or not path.is_relative_to(self.cache_root):
            raise ValueError(f"只能引用受管缓存内的路径：{path}")
        with self._retain_lock("_cache"):
            _ensure_plain_path(path, directory=path.is_dir())
            yield

    def verify_files(
        self, model_id: str, weight_ids: tuple[str, ...] | None = None
    ) -> None:
        """在持有 lease 时检查所用文件，不限制用户修改的大小或哈希。"""
        model = self._model(model_id)
        if not self._is_retained(model_id):
            raise RuntimeError("校验模型前必须持有模型 lease")
        selected = None if weight_ids is None else set(weight_ids)
        known_weight_ids = {weight.id for weight in model.weights}
        if selected is not None and not selected <= known_weight_ids:
            raise ValueError("模型校验请求包含未知权重")
        selected_paths = (
            self._weight_paths(model, selected) if selected is not None else None
        )
        for member, path, _ in self._expected_files(model):
            if (
                member.role == "weight"
                and selected_paths is not None
                and model.install_path(member.path) not in selected_paths
            ):
                continue
            if member.role not in {"weight", "runtime"}:
                continue
            _ensure_plain_path(path)
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"模型文件缺失或为空：{path}")

    def cleanup_cache(self, model_ids: tuple[str, ...] = ()) -> OperationResult:
        """只清理受管缓存；资源被本实例或其他实例占用时拒绝。"""
        selected = set(model_ids)
        try:
            lock_ids = tuple(sorted(self._catalog_loader().keys() | selected))
            for model_id in lock_ids:
                self._model(model_id)
            if self._is_retained("_cache"):
                raise RuntimeError("仍有活跃缓存引用，不能清理")
            if any(self._is_retained(model_id) for model_id in lock_ids):
                raise RuntimeError("仍有任务占用模型缓存，不能清理")
            with ExitStack() as stack:
                stack.enter_context(self._model_lock("_cache"))
                stack.enter_context(self._model_lock("mangajanai-cli"))
                for model_id in lock_ids:
                    stack.enter_context(self._model_lock(model_id))
                cache = self.cache_root
                _ensure_plain_path(cache, directory=True)
                if not cache.exists():
                    return OperationResult("succeeded", stats={"removed": 0})
                removed = 0
                for child in cache.iterdir():
                    if child == self.locks_root:
                        continue
                    if selected and child.name not in selected:
                        continue
                    _ensure_plain_path(child, directory=child.is_dir())
                    if child.is_dir():
                        self._remove_managed_tree(child)
                    elif child.is_file():
                        if not child.is_relative_to(self.cache_root):
                            raise ValueError(f"拒绝清理受管缓存外路径：{child}")
                        child.unlink()
                    else:
                        raise ValueError(f"缓存项不是普通文件或目录：{child}")
                    removed += 1
            return OperationResult("succeeded", stats={"removed": removed})
        except Exception as error:
            return OperationResult("failed", (Issue(None, str(error)),))

    def _set_state(self, model_id: str, state: tuple[str, str] | None) -> None:
        with self._guard:
            if state is None:
                self._states.pop(model_id, None)
            else:
                self._states[model_id] = state
