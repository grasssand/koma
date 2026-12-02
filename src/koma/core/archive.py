import io
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from natsort import natsorted
from PIL import Image

from koma.config import ExtensionsConfig
from koma.core.task import TaskCancelled, TaskControl

logger = logging.getLogger(__name__)

_EXTRACT_CLEANUP_LOCK = threading.Lock()
_LAST_EXTRACT_CLEANUP = 0.0
_EXTRACT_WORKSPACE_MAX_AGE = 30 * 24 * 60 * 60


def cleanup_stale_extract_workspaces(
    now: float | None = None, *, root: Path | None = None
) -> int:
    """删除超过七天的本工具中断解压目录；系统临时目录每日最多巡检一次。"""
    global _LAST_EXTRACT_CLEANUP
    current = time.time() if now is None else now
    with _EXTRACT_CLEANUP_LOCK:
        periodic = root is None
        if periodic and current - _LAST_EXTRACT_CLEANUP < 24 * 60 * 60:
            return 0
        scan_root = Path(tempfile.gettempdir() if root is None else root)
        if not scan_root.is_dir() or scan_root.is_symlink() or scan_root.is_junction():
            return 0
        scan_root = scan_root.resolve()
        removed = 0
        try:
            for path in scan_root.glob("koma_extract_*"):
                try:
                    if path.is_symlink() or path.is_junction() or not path.is_dir():
                        continue
                    if path.parent.resolve() != scan_root:
                        continue
                    if current - path.stat().st_mtime < _EXTRACT_WORKSPACE_MAX_AGE:
                        continue
                    shutil.rmtree(path)
                    removed += 1
                except OSError as error:
                    logger.debug("无法清理过期解压目录 %s: %s", path, error)
        finally:
            if periodic:
                _LAST_EXTRACT_CLEANUP = current
        return removed


type CompressionLevel = Literal["normal", "store"]


@dataclass(frozen=True)
class ExtractResult:
    root: Path
    members: dict[str, Path]
    workspace: Path | None = None


class ArchiveHandler:
    def __init__(self, config: ExtensionsConfig):
        self.config = config
        self.seven_zip = self._find_7z()

        if not self.seven_zip:
            logger.warning(
                "未找到 7-Zip，将使用 Python 原生库 (仅支持 zip/cbz，不支持 .7z/.cb7 且打包速度较慢)"
            )

    def _find_7z(self) -> str | None:
        if path_in_env := shutil.which("7z"):
            return path_in_env
        try:
            if getattr(sys, "frozen", False):
                base_path = Path(sys._MEIPASS) / "koma"  # type: ignore
            else:
                base_path = Path(__file__).parent.parent
            local_7z = base_path / "resources" / "7z" / "7z.exe"
            if local_7z.exists():
                return str(local_7z)
        except Exception:
            pass
        return None

    def _get_creation_flags(self):
        return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def _resolve_level(self, level: CompressionLevel = "normal") -> int:
        """
        解析压缩等级，根据当前使用的引擎返回对应的整数参数
        """
        is_store = level == "store"

        # 如果使用 7-Zip (0=Store, 5=Normal)
        if self.seven_zip:
            return 0 if is_store else 5

        # 如果使用 Python zipfile
        return zipfile.ZIP_STORED if is_store else zipfile.ZIP_DEFLATED

    def extract(
        self,
        archive_path: Path,
        output_root: Path,
        *,
        unwrap_single_directory: bool = True,
        control: TaskControl | None = None,
    ) -> ExtractResult:
        """每次在独占工作区解压，保留归档和内层目录的逻辑名称。"""
        if control:
            control.checkpoint()
        archive_path = Path(archive_path).resolve()
        output_root = Path(output_root).absolute()
        if any(self._is_link(p) for p in (output_root, *output_root.parents)):
            raise RuntimeError("解压工作区不能是链接目录")
        output_root.mkdir(parents=True, exist_ok=True)
        cleanup_stale_extract_workspaces(root=output_root)
        cleanup_stale_extract_workspaces()
        workspace = Path(tempfile.mkdtemp(prefix="koma_extract_", dir=output_root))
        container_dir = workspace / archive_path.stem
        try:
            if archive_path.stem in {"", ".", ".."}:
                raise ValueError("无效的归档名称")
            container_dir.mkdir()
            members: dict[str, Path] = {}
            if archive_path.suffix.lower() in {".zip", ".cbz"}:
                success = self._extract_zipfile(
                    archive_path, container_dir, members=members, control=control
                )
            elif self.seven_zip:
                success = self._extract_7z(
                    archive_path, container_dir, members=members, control=control
                )
            else:
                success = False
            if not success:
                raise RuntimeError(f"解压失败: {archive_path.name}")
            # 不跟随链接，也不允许提取结果逃离独占工作区。
            for _ in self._iter_files(container_dir, control=control):
                pass
            items = list(container_dir.iterdir())
            root = container_dir
            if (
                unwrap_single_directory
                and len(items) == 1
                and not self._is_link(items[0])
                and items[0].is_dir()
            ):
                root = items[0]
            if control:
                control.checkpoint()
            return ExtractResult(root.resolve(), members, workspace)
        except TaskCancelled:
            shutil.rmtree(workspace)
            raise
        except Exception as e:
            shutil.rmtree(workspace)
            raise RuntimeError(f"解压失败: {archive_path.name}: {e}") from e

    def pack(
        self,
        source_dir: Path,
        output_path: Path,
        fmt: str = "zip",
        level: CompressionLevel = "normal",
        *,
        include_directories: bool = False,
        control: TaskControl | None = None,
    ) -> bool:
        """打包目录，不按系统垃圾名称过滤成员。"""
        if control:
            control.checkpoint()
        real_fmt = {"cbz": "zip", "cb7": "7z"}.get(fmt, fmt)
        compression_arg = self._resolve_level(level)
        if self.seven_zip:
            return self._pack_7z(
                source_dir,
                output_path,
                real_fmt,
                compression_arg,
                control=control,
            )
        if real_fmt == "7z":
            logger.error("未找到 7-Zip，无法创建 .7z/.cb7 格式归档")
            return False
        logger.info(f"使用 Python 原生打包: {output_path.name} (Level: {level})")
        return self._pack_zipfile(
            source_dir,
            output_path,
            compression_arg,
            include_directories=include_directories,
            control=control,
        )

    @staticmethod
    def _read_cover_image(stream, *, control: TaskControl | None = None) -> Image.Image:
        """解码并脱离来源流，保留 EXIF；取消时释放已复制的图片。"""
        with Image.open(stream) as source:
            source.load()
            if control:
                control.checkpoint()
            image = source.copy()
            try:
                if control:
                    control.checkpoint()
            except TaskCancelled:
                image.close()
                raise
            return image

    def extract_cover(
        self, archive_path: Path, *, control: TaskControl | None = None
    ) -> Image.Image | None:
        """按自然顺序读取首张可解码图片；返回值由调用者关闭，不写出成员。"""
        if control:
            control.checkpoint()
        if archive_path.suffix.lower() in [".zip", ".cbz"]:
            try:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    images = []
                    for info in zf.infolist():
                        if control:
                            control.checkpoint()
                        if (
                            not info.is_dir()
                            and Path(info.filename).suffix.lower()
                            in self.config.all_supported_img
                        ):
                            if not self._is_safe_member(
                                archive_path.parent.resolve(), info.filename
                            ) or stat.S_ISLNK(info.external_attr >> 16):
                                logger.warning(
                                    "跳过不安全的封面成员 %s: %s",
                                    archive_path,
                                    info.filename,
                                )
                                continue
                            images.append(info)
                    for info in natsorted(images, key=lambda entry: entry.filename):
                        if control:
                            control.checkpoint()
                        try:
                            with zf.open(info) as stream:
                                return self._read_cover_image(stream, control=control)
                        except TaskCancelled:
                            raise
                        except Exception as e:
                            if control:
                                control.checkpoint()
                            logger.warning(
                                "无法读取封面候选 %s [%s]: %s",
                                archive_path,
                                info.filename,
                                e,
                            )
                    logger.warning("归档没有可解码封面: %s", archive_path)
                    return None
            except TaskCancelled:
                raise
            except Exception as e:
                if control:
                    control.checkpoint()
                logger.warning("原生 ZIP 提取封面失败 %s: %s", archive_path, e)

        if not self.seven_zip:
            logger.warning("无法读取归档封面，缺少 7-Zip: %s", archive_path)
            return None

        try:
            if control:
                control.checkpoint()
            list_cmd = [
                self.seven_zip,
                "l",
                "-slt",
                "-ba",
                "-sccUTF-8",
                "--",
                str(archive_path.resolve()),
            ]
            list_res = subprocess.run(
                list_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                creationflags=self._get_creation_flags(),
            )
            if control:
                control.checkpoint()

            if list_res.returncode != 0:
                logger.warning("7-Zip 无法列出封面候选: %s", archive_path)
                return None

            paths = []
            for line in list_res.stdout.splitlines():
                if control:
                    control.checkpoint()
                if line.startswith("Path = "):
                    name = line.split(" = ", 1)[1]
                    if self._is_safe_member(
                        archive_path.parent.resolve(), name.replace("\\", "/")
                    ):
                        paths.append(name)
                    else:
                        logger.warning(
                            "跳过不安全的封面成员 %s: %s", archive_path, name
                        )

            images = natsorted(
                [
                    n
                    for n in paths
                    if Path(n).suffix.lower() in self.config.all_supported_img
                ]
            )

            if not images:
                logger.warning("归档没有可解码封面: %s", archive_path)
                return None

            for target_file in images:
                if control:
                    control.checkpoint()
                # 禁用通配符并通过包含参数传入字面成员名，避免开关/列表文件歧义。
                ext_cmd = [
                    self.seven_zip,
                    "e",
                    "-so",
                    "-spd",
                    "-ssc",
                    "-r-",
                    f"-i!{target_file}",
                    "--",
                    str(archive_path.resolve()),
                ]
                try:
                    ext_res = subprocess.run(
                        ext_cmd,
                        capture_output=True,
                        creationflags=self._get_creation_flags(),
                    )
                    if control:
                        control.checkpoint()
                    if ext_res.returncode != 0 or not ext_res.stdout:
                        logger.warning(
                            "7-Zip 无法读取封面候选 %s [%s]", archive_path, target_file
                        )
                        continue
                    with io.BytesIO(ext_res.stdout) as stream:
                        return self._read_cover_image(stream, control=control)
                except TaskCancelled:
                    raise
                except Exception as e:
                    if control:
                        control.checkpoint()
                    logger.warning(
                        "无法读取封面候选 %s [%s]: %s", archive_path, target_file, e
                    )
            logger.warning("归档没有可解码封面: %s", archive_path)

        except TaskCancelled:
            raise
        except Exception as e:
            if control:
                control.checkpoint()
            logger.warning("7-Zip 提取封面失败 %s: %s", archive_path, e)

        return None

    def _extract_7z(
        self,
        archive_path: Path,
        output_dir: Path,
        *,
        members: dict[str, Path] | None = None,
        control: TaskControl | None = None,
    ) -> bool:
        # 先检查目录清单；拒绝链接条目，避免提取时通过链接写出工作区。
        if control:
            control.checkpoint()
        result = subprocess.run(
            [
                self.seven_zip,
                "l",
                "-slt",
                "-ba",
                "-sccUTF-8",
                str(archive_path.resolve()),
            ],
            check=True,
            capture_output=True,
            creationflags=self._get_creation_flags(),
        )
        listing = result.stdout.decode("utf-8", errors="strict").replace("\r\n", "\n")
        for block in listing.split("\n\n"):
            if control:
                control.checkpoint()
            fields = dict(
                line.split(" = ", 1) for line in block.splitlines() if " = " in line
            )
            name = fields.get("Path")
            if name is None:
                continue
            if (
                not self._is_safe_member(output_dir.resolve(), name.replace("\\", "/"))
                or "Symbolic Link" in fields
                or "Hard Link" in fields
                or "Reparse Point" in fields
                or "l" in fields.get("Attributes", "")
                or "L" in fields.get("Attributes", "")
                or fields.get("Mode", "").startswith("l")
            ):
                raise ValueError("压缩包含越界路径或链接")
            if members is not None:
                members[name] = (
                    output_dir / Path(*PurePosixPath(name.replace("\\", "/")).parts)
                ).resolve()
        cmd = [
            self.seven_zip,
            "x",
            str(archive_path.resolve()),
            f"-o{output_dir.resolve()}",
            "-y",
            "-aoa",
        ]
        if control:
            control.checkpoint()
        success = self._run_subprocess(cmd)
        if control:
            control.checkpoint()
        return success

    @staticmethod
    def _is_safe_member(base: Path, name: str) -> bool:
        """
        校验压缩包成员名不会写到解压目录之外（zip-slip）。

        zip 成员名一律用 "/" 分隔，因此按 POSIX 语义解析：
        拒绝绝对路径、上跳的 ".."、以及带盘符的写法（Windows 上
        `base / "C:/x"` 会直接跳出 base）。
        """
        if "\\" in name or "\x00" in name or ":" in name:
            return False
        member = PurePosixPath(name)

        if member.is_absolute() or ".." in member.parts:
            return False
        if ":" in name.split("/")[0]:
            return False

        try:
            target = (base / Path(*member.parts)).resolve()
        except (OSError, ValueError):
            return False

        return target == base or base in target.parents

    def _extract_zipfile(
        self,
        archive_path: Path,
        output_dir: Path,
        *,
        members: dict[str, Path] | None = None,
        control: TaskControl | None = None,
    ) -> bool:
        try:
            base = output_dir.resolve()
            with zipfile.ZipFile(archive_path, "r") as zf:
                unsafe = [
                    info.filename
                    for info in zf.infolist()
                    if not self._is_safe_member(base, info.filename)
                    or stat.S_ISLNK(info.external_attr >> 16)
                ]
                if unsafe:
                    logger.error(
                        f"⛔ 压缩包 {archive_path.name} 含越界路径，已拒绝解压: "
                        f"{unsafe[:3]}"
                    )
                    return False
                for info in zf.infolist():
                    if control:
                        control.checkpoint()
                    extracted = Path(zf.extract(info, base)).resolve()
                    if members is not None:
                        members[info.filename] = extracted
            if control:
                control.checkpoint()
            return True
        except TaskCancelled:
            raise
        except Exception as e:
            logger.error(f"Zipfile error: {e}")
            return False

    def _pack_7z(
        self,
        source_dir: Path,
        output_path: Path,
        fmt: str,
        mx_level: int,
        *,
        control: TaskControl | None = None,
    ) -> bool:
        output_path = output_path.resolve()
        try:
            for _ in self._iter_files(source_dir, control=control):
                pass
        except OSError as e:
            logger.error(f"无法完整读取打包目录: {e}")
            return False
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.seven_zip,
            "a",
            str(output_path),
            ".",
            f"-t{fmt}",
            f"-mx={mx_level}",
            "-mmt=on",
            "-bsp0",
            "-bso0",
        ]
        if control:
            control.checkpoint()
        success = self._run_subprocess(cmd, cwd=str(source_dir))
        if control:
            control.checkpoint()
        return success

    def _pack_zipfile(
        self,
        source_dir: Path,
        output_path: Path,
        zip_method: int,
        *,
        include_directories: bool = False,
        control: TaskControl | None = None,
    ) -> bool:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(output_path, "w", zip_method) as zf:
                for file_path in self._iter_files(
                    source_dir,
                    include_directories=include_directories,
                    control=control,
                ):
                    zf.write(file_path, file_path.relative_to(source_dir))
            if control:
                control.checkpoint()
            return True
        except TaskCancelled:
            raise
        except Exception as e:
            logger.error(f"Zip pack error: {e}")
            return False

    @staticmethod
    def _is_link(path: Path) -> bool:
        return path.is_symlink() or path.is_junction()

    def _iter_files(
        self,
        source_dir: Path,
        *,
        include_directories: bool = False,
        control: TaskControl | None = None,
    ) -> Iterator[Path]:
        """完整遍历目录；读取失败或遇到链接时终止，不能静默打出残缺归档。"""

        def fail(error: OSError) -> None:
            raise error

        if self._is_link(source_dir):
            raise OSError(f"不允许链接目录: {source_dir}")
        base = source_dir.resolve(strict=True)
        for root, dirs, files in source_dir.walk(on_error=fail):
            if control:
                control.checkpoint()
            for name in dirs + files:
                if control:
                    control.checkpoint()
                entry = root / name
                if self._is_link(entry) or not entry.resolve().is_relative_to(base):
                    raise OSError(f"目录含链接或越界路径: {entry}")
            if include_directories:
                for name in dirs:
                    if control:
                        control.checkpoint()
                    yield root / name
            for name in files:
                if control:
                    control.checkpoint()
                yield root / name

    def _run_subprocess(self, cmd, cwd=None) -> bool:
        try:
            subprocess.run(
                cmd,
                cwd=cwd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=self._get_creation_flags(),
            )
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Command failed: {e.stderr.decode(errors='ignore')}")
            return False
