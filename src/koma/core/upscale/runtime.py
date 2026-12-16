"""按需安装与显式更新 MangaJaNaiCLI / DirectML 共享组件；不管理模型权重。"""

import hashlib
import json
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from koma.core.results import format_size
from koma.core.task import Issue, OperationResult, TaskCancelled, TaskControl, TaskEvent
from koma.core.upscale.catalog import (
    Asset,
    Model,
    ResourceFile,
    _digest,
    _size,
    relative_path,
)
from koma.core.upscale.models import (
    _CLI_RUNTIME_ID,
    ModelStatus,
    ModelStore,
    _ensure_plain_path,
    _OfficialRedirectHandler,
    _RecoveryError,
    _sha256_file,
)

_RESOURCE_ROOT = Path(__file__).resolve().parents[2] / "resources" / "upscale"
_INSTALL_GUIDANCE = "请在“管理模型 → 运行库”下载安装 MangaJaNaiCLI GPU 运行库"
_VERIFIED: dict[Path, tuple[int, ...]] = {}
_VERIFY_GUARD = threading.RLock()
_MANIFEST = ".koma-runtime.json"
_CLI_REPO = "the-database/MangaJaNaiCLI"
_RUNTIME_REPO = "the-database/animejanai-inference"
_CLI_FILES = {"mangajanai.exe", "aji.dll", "aji_dml.dll"}
_DML_FILES = {"directml.dll", "onnxruntime.dll"}


@dataclass(frozen=True)
class CliUpdate:
    current_revision: str
    model: Model


def _open_metadata_url(url: str, timeout: float):
    request = urllib.request.Request(
        url, headers={"User-Agent": "Koma-App", "Accept": "application/vnd.github+json"}
    )
    return urllib.request.build_opener(_OfficialRedirectHandler()).open(
        request, timeout=timeout
    )


def _manifest(model: Model) -> dict:
    return {
        "schema_version": 1,
        "revision": model.revision,
        "source_url": model.license_source,
        "assets": [
            {
                "url": asset.url,
                "size_bytes": asset.size_bytes,
                "sha256": asset.sha256,
                "format": asset.format,
                "files": [asdict(member) for member in asset.files],
            }
            for asset in model.assets
        ],
    }


def _cli_file(path: str) -> bool:
    return (
        path in _CLI_FILES
        or bool(re.fullmatch(r"(?:concrt|msvcp|vcruntime)\d+[\w.]*\.dll", path))
        or path.lower() in {"license", "license.txt", "license.md"}
    )


def _asset_url(url: str, *, cli_version: str | None = None) -> str:
    parsed = urlsplit(url)
    expected = (
        f"/{_CLI_REPO}/releases/download/{cli_version}/mangajanai-windows-x64.zip"
        if cli_version is not None
        else rf"/{_RUNTIME_REPO}/releases/download/runtime-\d+/dml-runtime-windows-x64\.7z"
    )
    if (
        parsed.scheme != "https"
        or parsed.netloc != "github.com"
        or parsed.query
        or parsed.fragment
        or not (
            parsed.path == expected
            if cli_version is not None
            else re.fullmatch(expected, parsed.path)
        )
    ):
        raise ValueError("运行库更新只接受官方 CLI 和 DirectML 发布包")
    return url


def _member(raw: dict, *, cli: bool, size_key: str = "size_bytes") -> ResourceFile:
    path = relative_path(raw["path"])
    if "/" in path or not (
        _cli_file(path)
        if cli
        else path.lower().endswith(".dll")
        or (path.lower().endswith(".txt") and "license" in path.lower())
    ):
        raise ValueError(f"运行库文件不在允许的组件范围内：{path}")
    return ResourceFile(
        path,
        _size(raw[size_key]),
        _digest(raw["sha256"]),
        "runtime" if path.lower().endswith((".exe", ".dll")) else "license",
    )


def _installed_model(raw: dict, base: Model) -> Model:
    match = re.fullmatch(r"(v\d+\.\d+\.\d+)-(runtime-\d+)", raw["revision"])
    if raw["schema_version"] != 1 or match is None or len(raw["assets"]) != 2:
        raise ValueError("运行库安装记录格式无效")
    version = match[1]
    source = f"https://github.com/{_CLI_REPO}/tree/{version}"
    if raw["source_url"] != source:
        raise ValueError("运行库安装记录不是官方 CLI 版本")
    assets = []
    seen = set()
    for index, item in enumerate(raw["assets"]):
        files = tuple(_member(member, cli=index == 0) for member in item["files"])
        paths = {member.path.casefold() for member in files}
        required = _CLI_FILES if index == 0 else _DML_FILES
        if not required <= paths or len(paths) != len(files) or seen & paths:
            raise ValueError("运行库安装记录缺少必要组件或包含重复路径")
        seen.update(paths)
        if item["format"] != ("zip" if index == 0 else "7z"):
            raise ValueError("运行库包格式不受支持")
        assets.append(
            Asset(
                _asset_url(item["url"], cli_version=version if index == 0 else None),
                _size(item["size_bytes"]),
                _digest(item["sha256"]),
                item["format"],
                files,
            )
        )
    return replace(
        base, revision=raw["revision"], license_source=source, assets=tuple(assets)
    )


@cache
def _runtime_model() -> Model:
    """只接受随 Koma 发布的固定清单，不读取用户安装目录中的执行规则。"""
    raw = json.loads((_RESOURCE_ROOT / "cli-runtime.json").read_text(encoding="utf-8"))
    assets = tuple(
        Asset(
            item["url"],
            item["size_bytes"],
            item["sha256"],
            item["format"],
            tuple(
                ResourceFile(
                    relative_path(member["path"]),
                    member["size_bytes"],
                    member["sha256"],
                    member["role"],
                )
                for member in item["files"]
            ),
        )
        for item in raw["assets"]
    )
    return Model(
        _CLI_RUNTIME_ID,
        raw["revision"],
        "MangaJaNaiCLI GPU 运行库",
        "cli",
        (),
        ("win32-amd64",),
        "GPL-3.0",
        raw["source_url"],
        (_RESOURCE_ROOT / "mangajanai-cli-GPL-3.0.txt").read_text(encoding="utf-8"),
        assets,
        (),
        "MangaJaNai 与 IllustrationJaNai 共用的 GPU 推理程序和 DirectML 组件；"
        "仅支持 Windows x64，CPU 不需要此运行库。",
        executable="mangajanai.exe",
        supports_cpu=False,
    )


class _RuntimeStore(ModelStore):
    """复用模型库的下载、归档检查、锁和事务发布，只改变受管根。"""

    def __init__(self, config_dir: Path, model: Model) -> None:
        super().__init__(config_dir, catalog_loader=lambda: {model.id: model})
        self.root = self.models_dir / "runtimes"
        self.staging_root = self.root / ".staging"
        self.migrations_root = self.root / ".migrations"

    def _legacy_sources(self, model: Model) -> tuple[Path, ...]:
        # 共享组件从未使用旧模型布局，绝不迁移或改写用户模型目录。
        return ()

    def _publish_models(self, models, staged, work, control, **kwargs) -> None:
        # 记录随整个目录一同提交或回滚，修复已更新版本时也不能丢失版本信息。
        for model in models:
            if model.id in staged:
                (staged[model.id] / _MANIFEST).write_text(
                    json.dumps(_manifest(model), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        super()._publish_models(models, staged, work, control, **kwargs)


class CliRuntime:
    def __init__(self, config_dir: Path) -> None:
        self._base = _runtime_model()
        self._base_manifest = _manifest(self._base)
        self._model = self._base
        self._store = _RuntimeStore(config_dir, self._model)
        self._store._catalog_loader = lambda: {self._model.id: self._model}
        self.root = self._store.root / self._model.id
        self._manifest_identity: tuple[int, ...] | None = None
        self._manifest_error = ""
        self._open_metadata = _open_metadata_url

    def _sync_model(self) -> None:
        path = self.root / _MANIFEST
        try:
            _ensure_plain_path(path)
            if not path.exists():
                self._model = self._base
                self._manifest_identity = None
                self._manifest_error = ""
                return
            info = path.stat()
            identity = (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
            if identity == self._manifest_identity:
                return
            if info.st_size > 2_000_000:
                raise ValueError("运行库安装记录过大")
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._model = (
                self._base
                if raw == self._base_manifest
                else _installed_model(raw, self._base)
            )
            self._manifest_identity = identity
            self._manifest_error = ""
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._manifest_error = f"无法读取运行库安装记录：{error}；请检查 {path}"

    @property
    def model(self) -> Model:
        """供管理界面读取已安装版本；没有安装记录时使用内置基线。"""
        self._sync_model()
        return self._model

    def model_path(self, create: bool = False) -> Path:
        """返回受管运行库目录，打开文件夹时可显式创建。"""
        self._sync_model()
        return self._store.model_path(self._model.id, create=create)

    def status(self) -> ModelStatus:
        """只核对文件路径与大小，不在界面线程计算组件哈希。"""
        self._sync_model()
        status = self._store.status(self._model.id)
        if self._manifest_error and status.state != "in_use":
            return replace(status, state="broken", message=self._manifest_error)
        if status.state == "ready" and not self.available():
            return replace(
                status,
                state="broken",
                message="运行库缺少文件或文件大小不符，请重新下载安装。",
            )
        return status

    @property
    def supported(self) -> bool:
        return self._store._platform_check(self._model)

    @property
    def download_bytes(self) -> int:
        return self.model.download_bytes

    @property
    def installed_bytes(self) -> int:
        return self.model.model_bytes

    def available(self) -> bool:
        """界面仅检查安全路径、普通文件及安装大小，不计算文件哈希。"""
        self._sync_model()
        if self._manifest_error:
            return False
        if not self.supported:
            return False
        try:
            _ensure_plain_path(self.root, directory=True)
            for asset in self._model.assets:
                for member in asset.files:
                    path = self.root / member.path
                    _ensure_plain_path(path)
                    if not path.is_file() or path.stat().st_size != member.size_bytes:
                        return False
            return True
        except (OSError, ValueError):
            return False

    def verify(self) -> Path:
        """工作线程校验已安装组件；文件身份改变后必须重新计算哈希。"""
        if not self.available():
            raise RuntimeError(_INSTALL_GUIDANCE)
        for asset in self._model.assets:
            for member in asset.files:
                path = self.root / member.path
                _ensure_plain_path(path)
                before = path.stat()
                identity = (
                    before.st_dev,
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                )
                with _VERIFY_GUARD:
                    if _VERIFIED.get(path) == identity:
                        continue
                    digest = _sha256_file(path)
                    after = path.stat()
                    if identity != (
                        after.st_dev,
                        after.st_ino,
                        after.st_size,
                        after.st_mtime_ns,
                        after.st_ctime_ns,
                    ):
                        raise RuntimeError(f"推理组件在校验时发生变化：{path}")
                    if digest != member.sha256:
                        raise RuntimeError(
                            f"推理组件 SHA-256 校验失败：{path}；{_INSTALL_GUIDANCE}"
                        )
                    _VERIFIED[path] = identity
        return self.root / self._model.executable

    def install(
        self, control: TaskControl, emit: Callable[[TaskEvent], None]
    ) -> OperationResult:
        """独立安装或由模型下载补齐；失败和取消保留原组件与全部权重。"""
        try:
            control.checkpoint()
            self._sync_model()
            if self._manifest_error:
                raise RuntimeError(self._manifest_error)
            if not self.supported:
                raise RuntimeError(
                    "MangaJaNaiCLI GPU 推理组件仅支持 Windows x64；CPU 不需要此组件"
                )
            try:
                self.verify()
            except (OSError, ValueError, RuntimeError):
                # 只对受管组件整目录事务更换；绝不对权重执行 force 安装。
                return self._store.install(self._model.id, control, emit, force=True)
            control.checkpoint()
            return OperationResult("succeeded", stats={"already_ready": 1})
        except TaskCancelled:
            return OperationResult("cancelled")
        except Exception as error:
            return OperationResult("failed", (Issue(None, str(error)),))

    def remove(
        self, control: TaskControl, emit: Callable[[TaskEvent], None]
    ) -> OperationResult:
        """只删除共享运行库；排队或运行占用时拒绝，不触碰模型权重。"""
        return self._store.remove(self._model.id, control, emit)

    def _fetch_metadata(self, url: str, control: TaskControl) -> bytes:
        control.checkpoint()
        with self._open_metadata(url, 15.0) as response:
            final = urlsplit(response.geturl())
            if final.scheme != "https" or final.hostname not in {
                "api.github.com",
                "raw.githubusercontent.com",
                "github.com",
                "release-assets.githubusercontent.com",
                "objects.githubusercontent.com",
            }:
                raise ValueError("更新信息重定向到非官方 HTTPS 地址")
            data = response.read(2_000_001)
        control.checkpoint()
        if len(data) > 2_000_000:
            raise ValueError("运行库更新信息超过大小限制")
        return data

    def check_update(
        self, control: TaskControl, emit: Callable[[TaskEvent], None]
    ) -> OperationResult:
        """只在用户请求时查询最新稳定版；不下载程序或模型。"""
        try:
            current = self.model
            if not self.supported:
                raise RuntimeError("MangaJaNaiCLI GPU 运行库仅支持 Windows x64")
            if self._manifest_error:
                raise RuntimeError(self._manifest_error)
            release = json.loads(
                self._fetch_metadata(
                    f"https://api.github.com/repos/{_CLI_REPO}/releases/latest", control
                )
            )
            version = release["tag_name"]
            if (
                release["draft"]
                or release["prerelease"]
                or not re.fullmatch(r"v\d+\.\d+\.\d+", version)
            ):
                raise ValueError("官方最新发布不是受支持的稳定版本")
            current_version = re.match(r"v(\d+)\.(\d+)\.(\d+)", current.revision)
            latest = tuple(map(int, version[1:].split(".")))
            if current_version is not None and latest <= tuple(
                map(int, current_version.groups())
            ):
                update = None
                message = (
                    f"当前已是最新版本：{current.revision}"
                    if self.available()
                    else f"官方最新版本：{version}；本地运行库未安装或不完整，请点击“下载安装”。"
                )
            else:
                asset = next(
                    item
                    for item in release["assets"]
                    if item["name"] == "mangajanai-windows-x64.zip"
                )
                digest = asset["digest"]
                if not isinstance(digest, str) or not digest.startswith("sha256:"):
                    raise ValueError("官方发布缺少 SHA-256，不能自动更新")
                cli = Asset(
                    _asset_url(asset["browser_download_url"], cli_version=version),
                    _size(asset["size"]),
                    _digest(digest[7:]),
                    "zip",
                    (),
                )
                source = self._fetch_metadata(
                    f"https://raw.githubusercontent.com/{_CLI_REPO}/{version}/src/setup.rs",
                    control,
                ).decode("utf-8")
                pins = {}
                for key in (
                    "RUNTIME_REPO",
                    "RUNTIME_TAG",
                    "RUNTIME_INDEX_SHA256_WINDOWS",
                ):
                    pin = re.search(rf'(?m)^const {key}: &str = "([^"]+)";', source)
                    if pin is None:
                        raise ValueError("新版本的运行库依赖格式已变化，保留当前版本")
                    pins[key] = pin[1]
                tag = pins["RUNTIME_TAG"]
                if pins["RUNTIME_REPO"] != _RUNTIME_REPO or not re.fullmatch(
                    r"runtime-\d+", tag
                ):
                    raise ValueError("新版本没有受支持的官方 DirectML 依赖")
                index = self._fetch_metadata(
                    f"https://github.com/{_RUNTIME_REPO}/releases/download/{tag}/packs-windows-x64.json",
                    control,
                )
                if hashlib.sha256(index).hexdigest() != _digest(
                    pins["RUNTIME_INDEX_SHA256_WINDOWS"]
                ):
                    raise ValueError("DirectML 发布清单 SHA-256 校验失败")
                pack = next(
                    item
                    for item in json.loads(index)["packs"]
                    if item["name"] == "dml-runtime"
                )
                files = tuple(
                    _member(item, cli=False, size_key="bytes") for item in pack["files"]
                )
                dml = Asset(
                    _asset_url(pack["url"]),
                    _size(pack["bytes"]),
                    _digest(pack["sha256"]),
                    "7z",
                    files,
                )
                if not {member.path.casefold() for member in files} >= _DML_FILES:
                    raise ValueError("DirectML 发布清单缺少必要组件")
                model = replace(
                    current,
                    revision=f"{version}-{tag}",
                    assets=(cli, dml),
                    license_source=f"https://github.com/{_CLI_REPO}/tree/{version}",
                )
                update = CliUpdate(current.revision, model)
                message = (
                    f"发现新版本：{current.revision} → {model.revision}，"
                    f"下载 {format_size(model.download_bytes)}"
                )
            emit(
                TaskEvent(
                    control.task_id, None, "runtime_update", message, payload=update
                )
            )
            return OperationResult(
                "succeeded", stats={"update_available": int(update is not None)}
            )
        except TaskCancelled:
            return OperationResult("cancelled")
        except Exception as error:
            return OperationResult(
                "failed", (Issue(None, f"检查运行库更新失败：{error}"),)
            )

    def _stage_update(
        self, model, staged, download_root, handler, control, emit
    ) -> Model:
        assets = []
        seen = set()
        for index, asset in enumerate(model.assets):
            part = download_root / f"{index}.{asset.format}"
            self._store._download(asset, part, model, control, emit, index)
            extraction = handler.extract(
                part,
                download_root / f"extract-{index}",
                unwrap_single_directory=False,
                control=control,
            )
            files = []
            expected = {member.path: member for member in asset.files}
            for name, source in extraction.members.items():
                _ensure_plain_path(source, directory=source.is_dir())
                if source.is_dir():
                    continue
                path = relative_path(name)
                if (index == 0 and ("/" in path or not _cli_file(path))) or (
                    index != 0 and path not in expected
                ):
                    continue
                control.checkpoint()
                _ensure_plain_path(source)
                if not source.is_file() or not source.is_relative_to(extraction.root):
                    raise ValueError(f"运行库成员不是安全普通文件：{path}")
                member = _member(
                    {
                        "path": path,
                        "size_bytes": source.stat().st_size,
                        "sha256": _sha256_file(source),
                    },
                    cli=index == 0,
                )
                if index != 0 and member != expected[path]:
                    raise ValueError(f"DirectML 成员校验失败：{path}")
                if path.casefold() in seen:
                    raise ValueError(f"运行库成员目标冲突：{path}")
                seen.add(path.casefold())
                shutil.move(str(source), staged / path)
                files.append(member)
            if index != 0 and {member.path for member in files} != expected.keys():
                raise ValueError("DirectML 更新包缺少发布清单中的文件")
            assets.append(replace(asset, files=tuple(files)))
            self._store._emit(
                control, emit, model, f"已校验更新包：{index + 1}/{len(model.assets)}"
            )
            shutil.rmtree(extraction.workspace)
            part.unlink()
        candidate = replace(model, assets=tuple(assets))
        return _installed_model(_manifest(candidate), self._base)

    @staticmethod
    def _validate_runtime(directory: Path, control: TaskControl) -> None:
        """发布前检查现有参数和 DirectML 设备协议，不运行 setup 或下载可选组件。"""
        executable = directory / "mangajanai.exe"
        options = {
            "shell": False,
            "cwd": directory,
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "check": False,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        control.checkpoint()
        help_result = subprocess.run([str(executable), "--help"], **options)
        required = {
            "--no-config",
            "--model",
            "--aji-dir",
            "--backend",
            "--device",
            "--native",
            "--format",
            "--no-auto-levels",
            "--gray-threshold",
            "--tile",
            "--overlap",
            "--streams",
            "--workers",
            "--cache-dir",
            "--progress",
            "--verbose",
            "--list-devices",
        }
        if help_result.returncode or not required <= set(
            re.findall(r"--[a-z-]+", help_result.stdout)
        ):
            raise RuntimeError("新版本 CLI 命令接口不兼容，保留当前版本")
        control.checkpoint()
        devices = subprocess.run(
            [
                str(executable),
                "--list-devices",
                "--backend",
                "directml",
                "--aji-dir",
                str(directory),
            ],
            **options,
        )
        if devices.returncode:
            raise RuntimeError(
                f"新版本 DirectML 初始化失败：{devices.stderr or devices.stdout}"
            )
        data = json.loads(devices.stdout)
        if not isinstance(data, list) or any(
            not isinstance(item, dict) or "id" not in item for item in data
        ):
            raise RuntimeError("新版本 CLI 设备协议不兼容，保留当前版本")
        control.checkpoint()

    def update(
        self, update: CliUpdate, control: TaskControl, emit: Callable[[TaskEvent], None]
    ) -> OperationResult:
        """用户确认后整目录提交；下载、验证或发布失败时保留原版本和自定义文件。"""
        work = None
        preserve = False
        try:
            control.checkpoint()
            if not self.supported:
                raise RuntimeError("MangaJaNaiCLI GPU 运行库仅支持 Windows x64")
            with self._store._management_lock((self.model,)):
                if (
                    self._manifest_error
                    or self.model.revision != update.current_revision
                ):
                    raise RuntimeError("当前运行库版本已改变或记录损坏，请重新检查更新")
                handler = self._store._archive_factory()
                if not handler.seven_zip:
                    raise RuntimeError(
                        "更新 DirectML 需要可用的 7-Zip，尚未下载任何更新包"
                    )
                self._store._check_space(update.model)
                snapshot = (
                    self._store._tree_snapshot(self.root)
                    if self.root.exists()
                    else None
                )
                work = Path(
                    tempfile.mkdtemp(
                        prefix="mangajanai-update-", dir=self._store.staging_root
                    )
                )
                staged = work / "model"
                staged.mkdir()
                self._store._set_state(
                    self._model.id, ("downloading", "正在下载运行库更新")
                )
                with tempfile.TemporaryDirectory(
                    prefix="update-", dir=self._store.downloads_root
                ) as directory:
                    model = self._stage_update(
                        update.model, staged, Path(directory), handler, control, emit
                    )
                self._store._set_state(
                    self._model.id, ("verifying", "正在验证新版本 CLI 与 DirectML")
                )
                self._validate_runtime(staged, control)
                if snapshot is not None:
                    managed = {_MANIFEST.casefold()}
                    managed.update(
                        member.path.casefold()
                        for asset in (*self._model.assets, *model.assets)
                        for member in asset.files
                    )
                    for relative, identity in snapshot.items():
                        control.checkpoint()
                        if relative == "." or relative.casefold() in managed:
                            continue
                        destination = staged / relative
                        if stat.S_ISDIR(identity[0]):
                            destination.mkdir(parents=True, exist_ok=True)
                        else:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(self.root / relative, destination)
                self._store._publish_models(
                    (model,),
                    {model.id: staged},
                    work,
                    control,
                    snapshots={self.root: snapshot} if snapshot is not None else None,
                )
                self._sync_model()
                self._store._emit(
                    control, emit, model, f"运行库已更新至 {model.revision}"
                )
            return OperationResult("succeeded", stats={"updated": 1})
        except _RecoveryError as error:
            preserve = True
            return OperationResult("failed", (Issue(None, str(error)),))
        except TaskCancelled:
            return OperationResult("cancelled")
        except Exception as error:
            return OperationResult("failed", (Issue(None, f"运行库更新失败：{error}"),))
        finally:
            self._store._set_state(self._model.id, None)
            if work is not None and not preserve:
                shutil.rmtree(work, ignore_errors=True)
