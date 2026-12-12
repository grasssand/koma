import logging
import os
import shutil
import sys
import tomllib
from copy import deepcopy
from pathlib import Path

import pytest

from koma.config import (
    ConfigManager,
    GlobalConfig,
    ScannerConfig,
    UpscaleConfig,
)
from koma.utils import get_log_file_path, setup_file_logging

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG = PROJECT_ROOT / "config.toml.example"


def test_load_missing_file_uses_config_directory_without_creating_file(tmp_path):
    manager = ConfigManager()
    manager.config_path = tmp_path / "not_here.toml"

    assert manager.load() == manager.get_default_config()
    assert not manager.config_path.exists()


def test_load_invalid_toml_falls_back_to_defaults(tmp_path, caplog):
    """配置文件语法损坏时降级为默认值，不应崩溃"""
    bad = tmp_path / "config.toml"
    bad.write_text("this is = = not valid toml", encoding="utf-8")

    manager = ConfigManager()
    manager.config_path = bad

    with caplog.at_level(logging.ERROR):
        cfg = manager.load()

    assert cfg == manager.get_default_config()
    assert "加载配置文件失败" in caplog.text


def test_save_load_roundtrip(tmp_path):
    """save 写出的文件能被 load 原样读回"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "新配置" / "config.toml"

    cfg = manager.get_default_config()
    cfg.app.width = 1234
    cfg.app.height = 567
    cfg.app.font_size = 13
    cfg.app.enable_file_log = False
    cfg.app.check_update_on_startup = True
    cfg.app.theme = "dark"
    cfg.converter.format = "webp"
    cfg.converter.quality = 88
    cfg.converter.lossless = True
    cfg.converter.webp_compression_level = 6
    cfg.converter.webp_preset = "photo"
    cfg.scanner.enable_ad_scan = True
    cfg.scanner.enable_custom_ad_scan = True
    cfg.scanner.enable_archive_scan = True
    cfg.extensions.convert = {".jpg", ".webp"}
    cfg.scanner.qr_whitelist = ["example.com", "aaa.com"]
    cfg.upscaler = UpscaleConfig(
        "realcugan",
        "illustrationjanai-detail",
        4,
        "fdat_xl",
        "gpu:0123456789abcdef0123456789abcdef",
    )
    before = deepcopy(cfg)

    manager.save(cfg)
    assert manager.config_path.exists()

    loaded = manager.load()

    assert cfg == before
    before.scanner.qr_whitelist = ["aaa.com", "example.com"]
    assert loaded == before


@pytest.mark.parametrize(
    ("setting", "value"),
    [("color_model", '"unknown"'), ("scale", "true"), ("device", '"gpu:0"')],
)
def test_invalid_upscaler_field_defaults_only_itself(tmp_path, caplog, setting, value):
    """非法高清化字段单独回退并警告，合法的同节与其它节均保留。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    valid = {
        "bw_model": '"realcugan"',
        "color_model": '"waifu2x"',
        "scale": "4",
        "color_network": '"fdat_m"',
        "device": '"cpu"',
    }
    valid[setting] = value
    manager.config_path.write_text(
        '[app]\nwidth = 1234\n[converter]\nformat = "webp"\n[upscaler]\n'
        + "\n".join(f"{name} = {item}" for name, item in valid.items()),
        encoding="utf-8",
    )
    expected = UpscaleConfig("realcugan", "waifu2x", 4, "fdat_m", device="cpu")
    setattr(expected, setting, getattr(UpscaleConfig(), setting))

    with caplog.at_level(logging.WARNING):
        cfg = manager.load()

    assert cfg.upscaler == expected
    assert cfg.app.width == 1234
    assert cfg.converter.format == "webp"
    assert f"upscaler.{setting}" in caplog.records[0].message


def test_unknown_upscaler_fields_are_warned_and_ignored(tmp_path, caplog):
    """不接纳自定义模型路径或下载地址，未知字段也不能丢失其它设置。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(
        "[app]\nwidth = 1234\n[upscaler]\nscale = 4\n"
        'model_path = "C:/weights/custom.onnx"\n'
        'url = "https://example.com/model.zip"\n'
        'page_mode = "color"\ndevice = "cpu"\n',
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        cfg = manager.load()

    assert cfg.app.width == 1234
    assert cfg.upscaler == UpscaleConfig(scale=4, device="cpu")
    assert "upscaler.model_path" in caplog.text
    assert "upscaler.url" in caplog.text
    assert "upscaler.page_mode" in caplog.text
    assert "upscaler.device" not in caplog.text
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    manager.save(cfg)
    raw = tomllib.loads(manager.config_path.read_text(encoding="utf-8"))
    assert raw["upscaler"] == vars(cfg.upscaler)
    assert raw["app"]["width"] == 1234


@pytest.mark.parametrize(
    "preferences",
    [
        ("realcugan", "waifu2x", 4, "", "cpu"),
        ("none", "none", 2, "", "auto"),
    ],
)
def test_upscaler_roundtrip_preserves_draft_and_live_config(tmp_path, preferences):
    """有效偏好完整往返；两类均不处理也允许保存草稿，不检查安装状态。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    cfg = manager.get_default_config()
    cfg.app.width = 1234
    cfg.upscaler = UpscaleConfig(*preferences)
    before = deepcopy(cfg)

    manager.save(cfg)

    assert cfg == before
    assert manager.load() == before
    raw = tomllib.loads(manager.config_path.read_text(encoding="utf-8"))
    assert raw["upscaler"] == vars(cfg.upscaler)


@pytest.mark.parametrize("layout", ["root", "ancestor", "data"])
@pytest.mark.parametrize(
    "junction", [False, True] if sys.platform == "win32" else [False]
)
def test_linked_config_root_keeps_settings_and_logs_together(
    tmp_path, monkeypatch, directory_link, layout, junction
):
    """配置根、其上级或独立数据目录链接时，读写与显示使用同一实际位置。"""
    actual = tmp_path / "实际 配置目录"
    actual.mkdir()
    alias = tmp_path / "链接目录"
    if layout == "data":
        alias.mkdir()
        for name in ("logs", "custom_ads"):
            (actual / name).mkdir()
            directory_link(alias / name, actual / name, junction=junction)
        entry = target = alias
        data_target = actual
    else:
        directory_link(alias, actual, junction=junction)
        entry = alias / "尚未创建" if layout == "ancestor" else alias
        target = actual / "尚未创建" if layout == "ancestor" else actual
        data_target = target
    monkeypatch.setenv("KOMA_CONFIG", str(entry / "config.toml"))
    manager = ConfigManager()
    cfg = manager.load()
    cfg.app.width = 1234
    manager.save(cfg)

    assert manager.config_path == target / "config.toml"
    assert manager.load() == cfg
    assert ConfigManager().load().app.width == 1234
    assert GlobalConfig(config_dir=entry).config_dir == cfg.config_dir == target
    cfg.custom_ad_dir.mkdir(exist_ok=True)
    (cfg.custom_ad_dir / "广告样本.png").write_bytes(b"user data")
    assert cfg.custom_ad_dir == data_target / "custom_ads"
    assert (data_target / "custom_ads/广告样本.png").read_bytes() == b"user data"

    root_logger = logging.getLogger()
    previous_handlers = tuple(root_logger.handlers)
    previous_level = root_logger.level
    try:
        path = setup_file_logging(entry)
        assert path == get_log_file_path(entry) == data_target / "logs/koma.log"
        logging.getLogger("koma").warning("链接配置目录日志验证")
        assert "链接配置目录日志验证" in path.read_text(encoding="utf-8")
    finally:
        for handler in tuple(root_logger.handlers):
            if handler not in previous_handlers:
                root_logger.removeHandler(handler)
                handler.close()
        root_logger.setLevel(previous_level)


def test_removed_system_junk_key_is_ignored_and_not_saved(tmp_path):
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(
        '[app]\nwidth = 1234\n[extensions]\nconvert = [".jpg"]\n'
        'system_junk = ["preview.jpg"]\n',
        encoding="utf-8",
    )

    loaded = manager.load()

    assert loaded.app.width == 1234
    assert loaded.extensions.convert == {".jpg"}
    assert not hasattr(loaded.extensions, "system_junk")
    manager.save(loaded)
    saved = tomllib.loads(manager.config_path.read_text(encoding="utf-8"))
    assert "system_junk" not in saved["extensions"]


@pytest.mark.parametrize(
    ("archive_settings", "expected"),
    [
        ("enable_archive_scan = true", True),
        ("include_archives = true", True),
        ("enable_archive_scan = false\ninclude_archives = true", False),
    ],
)
def test_scanner_archive_setting_keeps_existing_value(
    tmp_path, archive_settings, expected
):
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(f"[scanner]\n{archive_settings}\n", encoding="utf-8")

    loaded = manager.load()
    assert loaded.scanner.enable_archive_scan is expected

    manager.save(loaded)
    saved_scanner = tomllib.loads(manager.config_path.read_text("utf-8"))["scanner"]
    assert saved_scanner["enable_archive_scan"] is expected
    assert "include_archives" not in saved_scanner


def test_example_qr_whitelist_matches_runtime_config(tmp_path):
    """示例配置不能覆盖代码中已修正的二维码域名放行规则。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    shutil.copy(EXAMPLE_CONFIG, manager.config_path)

    assert manager.load().scanner.qr_whitelist == ScannerConfig().qr_whitelist


def test_legacy_config_does_not_enable_startup_update(tmp_path):
    """旧配置缺少启动检查选项时不联网，并保留其它设置。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(
        '[app]\nwidth = 1234\n[converter]\nformat = "webp"\n',
        encoding="utf-8",
    )

    cfg = manager.load()

    assert cfg.app.check_update_on_startup is False
    assert cfg.app.width == 1234
    assert cfg.converter.format == "webp"
    assert cfg.upscaler == UpscaleConfig()


@pytest.mark.parametrize("value", ['"true"', "1"])
def test_load_invalid_startup_update_retains_other_config(tmp_path, value):
    """非法启动检查开关只回退该字段，不丢弃其它有效配置。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(
        f"[app]\ncheck_update_on_startup = {value}\nwidth = 1234\n"
        '[converter]\nformat = "webp"\n',
        encoding="utf-8",
    )

    cfg = manager.load()

    assert cfg.app.check_update_on_startup is False
    assert cfg.app.width == 1234
    assert cfg.converter.format == "webp"


def test_get_app_dir_source_mode_is_project_root():
    """
    源码运行时「程序所在目录」必须是项目根，而不是 src/koma。

    回归背景：旧实现用 Path(__file__).parent.parent，算出来是 src/koma，
    而仓库根的 config.toml 在 src/koma/../../ —— 只有 cwd 恰好是仓库根时
    才会被读到，从别处启动会静默用默认配置。
    """
    assert ConfigManager._get_app_dir() == PROJECT_ROOT


def test_get_app_dir_frozen_uses_executable_dir(monkeypatch, tmp_path):
    """打包版「程序所在目录」是 exe 所在目录"""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Koma.exe"))

    assert ConfigManager._get_app_dir() == tmp_path


def test_find_config_path_env_override(tmp_path, monkeypatch):
    """KOMA_CONFIG 环境变量优先于所有候选路径"""
    target = tmp_path / "custom.toml"
    monkeypatch.setenv("KOMA_CONFIG", str(target))

    assert ConfigManager._find_config_path("config.toml") == target


def test_find_config_path_prefers_user_config_dir(tmp_path, monkeypatch):
    """用户配置目录存在时优先于程序目录"""
    monkeypatch.delenv("KOMA_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    user_cfg = tmp_path / "koma" / "config.toml"
    user_cfg.parent.mkdir(parents=True)
    user_cfg.write_text("[app]\n", encoding="utf-8")

    assert ConfigManager._find_config_path("config.toml") == user_cfg


def test_save_escapes_all_string_fields(tmp_path):
    """引号、反斜杠、控制字符与中文均可安全往返。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    cfg = manager.get_default_config()
    text = '中文 "字体" \\路径\n\t\r\b\f\x00\x1f\x7f'
    regex = r"(?P<artist>'''[\w\s]+)\"(?P<title>.*)\\"
    cfg.app.font = text
    cfg.app.monospace_font = text
    cfg.deduplicator.comic_dir_regex = regex
    for field_name in cfg.extensions.__dataclass_fields__:
        setattr(cfg.extensions, field_name, {text, "普通"})
    cfg.scanner.qr_whitelist = [text, "example.com"]

    manager.save(cfg)

    loaded = manager.load()
    assert loaded.app.font == text
    assert loaded.app.monospace_font == text
    assert loaded.deduplicator.comic_dir_regex == regex
    assert loaded.extensions == cfg.extensions
    assert loaded.scanner.qr_whitelist == sorted(cfg.scanner.qr_whitelist)


def test_save_updates_scoop_persist_hard_link_in_place(tmp_path):
    """保存配置更新硬链接所指的同一文件，Scoop persist 副本保持同步。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "apps" / "2.0.0" / "config.toml"
    manager.save(manager.get_default_config())
    persisted = tmp_path / "persist" / "config.toml"
    persisted.parent.mkdir()
    os.link(manager.config_path, persisted)
    original_identity = (
        manager.config_path.stat().st_dev,
        manager.config_path.stat().st_ino,
    )

    candidate = manager.load()
    candidate.app.width = 1400
    manager.save(candidate)

    assert manager.config_path.samefile(persisted)
    assert (persisted.stat().st_dev, persisted.stat().st_ino) == original_identity
    assert manager.load().app.width == 1400
    assert tomllib.loads(persisted.read_text(encoding="utf-8"))["app"]["width"] == 1400


@pytest.mark.parametrize("value", ["-1", "true"])
def test_load_invalid_max_workers_retains_other_config(tmp_path, value):
    """非法并发数只回退该字段，不丢弃其它有效设置。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    manager.config_path.write_text(
        f"[app]\nwidth = 1234\n[converter]\nmax_workers = {value}\n",
        encoding="utf-8",
    )

    cfg = manager.load()

    assert cfg.app.width == 1234
    assert cfg.converter.max_workers == 0


def test_save_invalid_string_preserves_original_file(tmp_path):
    """无法表示为合法 Unicode 的字符串不会破坏已有配置。"""
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    cfg = manager.get_default_config()
    manager.save(cfg)
    original = manager.config_path.read_bytes()
    cfg.app.font = "\ud800"

    with pytest.raises(tomllib.TOMLDecodeError):
        manager.save(cfg)

    assert manager.config_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [manager.config_path]


@pytest.mark.parametrize(
    ("section", "setting", "value"),
    [
        ("app", "check_update_on_startup", "true"),
        ("converter", "max_workers", True),
        ("upscaler", "scale", True),
        ("upscaler", "device", "gpu:0"),
    ],
)
def test_invalid_config_save_preserves_disk_and_live_config(
    tmp_path, section, setting, value
):
    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    live = manager.get_default_config()
    manager.save(live)
    original = manager.config_path.read_bytes()
    candidate = deepcopy(live)
    setattr(getattr(candidate, section), setting, value)
    before = deepcopy(candidate)

    with pytest.raises(ValueError):
        manager.save(candidate)

    assert candidate == before
    assert manager.load() == live
    assert manager.config_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [manager.config_path]
