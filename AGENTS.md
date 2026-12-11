# Koma 项目指南

## 项目简介

KOMA 是一个**本地漫画/同人本整理工具**（GUI 桌面应用）。核心能力：

- **扫描清理**：识别并剔除尾部广告二维码（WeChatQRCode）、清理 `.url`/`.txt`/`Thumbs.db` 等杂项
- **重命名**：文件夹内图片按自然顺序重命名为 `000, 001, ...`
- **格式转换**：基于 FFmpeg 多线程转 AVIF (SVT/AOM) / WebP / JPEG XL，生成 CSV 压缩率报告
- **归档查重**：递归扫描文件夹与压缩包，按文件名正则 + 封面相似度查重
- **合集装订**：把散图/单话文件夹/压缩包"装订"成合集，支持拖拽排序

> ⚠️ **最高优先级规则**：本工具会**删除、重命名、移动、覆盖用户文件**。
> 任何涉及文件变更的改动，必须先读下面的《文件操作的失败路径》一节。
> 中途失败会残留部分状态并导致用户数据丢失的改动，一律视为**阻断问题**。

## 技术栈

- **语言**：Python `>=3.12,<3.16`（`.python-version` 为 3.14）
- **依赖管理**：`uv`（src 布局，`pythonpath = "src"`）
- **GUI**：PySide6-Essentials / Qt Widgets，Fusion，原生 URL 路径拖放
- **图像处理**：OpenCV、Pillow、`onnxruntime`（仅封面相似度查重需要）、`natsort`（自然排序）
- **外部二进制**：FFmpeg（转换）、7-Zip（归档，缺失时回退 Python 原生 zip）
- **安全删除**：`send2trash`（进回收站，非 `os.remove`）
- **Lint/Format**：`ruff`（pre-commit hook，`line-length = 88`）
- **测试**：`pytest` + `pytest-cov`（addopts 自带 `--cov=koma`）
- **构建**：`uv build`（wheel）、`pyinstaller build.spec`（单文件 exe）

## 常用命令

```bash
uv sync                 # 安装运行时依赖
uv sync --all-groups    # 安装含 dev 依赖（ruff/pytest/pyinstaller/commitizen）
uv run koma             # 运行 GUI
uv run pytest           # 运行全部测试（含覆盖率）
uv run pytest tests/test_renamer.py -v   # 运行单个测试文件（加 --no-cov 可跳过覆盖率统计）
uv run ruff check .     # lint
uv run ruff format .    # 格式化
uv run cz bump          # commitizen 版本号 + changelog
uv build                # 打 wheel
uv run pyinstaller build.spec   # 打单文件 exe
```

### 排障

- **`uv sync` 会改写 `pyproject.toml` 与 `uv.lock`**：本机 uv 版本若与
  `[build-system] requires` 里的 `uv_build` 区间不匹配，uv 会自动上调该区间并重解析整个
  lock（可能产生上千行无关 diff）。提交前 `git diff` 确认；不想要就
  `git checkout -- pyproject.toml uv.lock`。
- **运行日志**：默认写到 `<配置目录>/logs/koma.log`（`RotatingFileHandler`，2MB × 3 备份），
  由 `[app].enable_file_log` 控制，可在 设置 → 常规 里关闭且**立即生效**
  （见 `utils.setup_file_logging` / `remove_file_logging`）。打包版是 `console=False`，
  stdout 无效，排查问题应看这个文件。

## 项目模块地图

```
src/koma/
├── main.py              # 唯一入口：加载配置/日志后惰性启动 Qt
├── config.py            # 配置模型：GlobalConfig / ConfigManager / 各 *Config dataclass / TOML 模版
├── utils.py             # 全局 logger（logging.getLogger("koma")）
├── core/                # 业务逻辑（无 GUI 依赖，可独立测试）
│   ├── scanner.py           # Scanner / ScanResult：扫描目录，分类 to_convert/to_copy/ads/junk/archives
│   ├── image_processor.py   # ImageProcessor / ImageInfo：判断动图/灰度图、二维码广告检测（cv2 + onnx）
│   ├── renamer.py           # Renamer：按自然顺序重命名图片（含两阶段重命名与回滚）
│   ├── converter.py         # Converter / Status / ConversionResult：FFmpeg 多线程转换 + CSV 报告
│   ├── command_generator.py # CommandGenerator：生成 FFmpeg 命令行参数（_opts_avif 等）
│   ├── deduplicator.py      # Deduplicator / DuplicateItem：文件名正则 + 封面相似度查重
│   ├── binder.py            # Binder：合集装订（合并/重命名/归档）
│   ├── archive.py           # ArchiveHandler / ExtractResult：安全归档与成员映射
│   ├── task.py              # GUI 无关的事件、取消、审核与结果契约
│   ├── operations.py        # 独占配置快照的五工具操作服务
│   ├── cleanup.py           # 清理候选分析/审核数据和安全归档发布
│   ├── selection.py         # 实体合并、最新项策略及跨组删除保护
│   └── workflow/            # 严格定义/原子存储/源保护执行器/节点适配
├── ui/                  # 唯一桌面界面
│   ├── app.py               # MainWindow / launch
│   ├── tasks.py             # 唯一持久 QThread 文件任务串行调度
│   ├── forms.py             # 工具与工作流共用参数表单
│   ├── widgets.py           # 原生路径/共享候选模型/缩略图/队列日志
│   ├── preview.py           # 后台 QImage / 主线程 QPixmap 预览
│   ├── pages/               # 工作流、五工具与设置/关于
│   └── workflow/            # 单链图元、事务编辑及统一撤销栈
└── resources/           # 内置资源：7z/、onnx/（模型）、licenses/、koma.ico
```

`tests/` 与 `core/` 模块基本一一对应：`conftest.py`、`test_scanner.py`、`test_converter.py`、
`test_renamer.py`、`test_deduplicator.py`、`test_binder.py`、`test_archive.py`、
`test_cmd_gen.py`、`test_image_processor.py`、`test_regex.py`、`test_config.py`。

## 架构约定

- **core 与 Qt 分离**：`core/*` 不依赖 Qt，只做纯逻辑，单测保持 GUI-free；界面通过 TaskManager → OperationService/WorkflowRunner 调用。
- **配置经 `GlobalConfig` 传递**：各 core 类在 `__init__` 接收对应 `*Config`（如 `ExtensionsConfig`、`ConverterConfig`、`ScannerConfig`、`DeduplicatorConfig`），不要直接读全局单例。
- **顺序一律用 `natsorted`**：图片/文件排序用 `natsort.natsorted`（自然序，`2 < 10`），不要用裸 `sorted`。
- **删除边界**：独立工具用户文件用 `send2trash`；工作流只允许在本次拥有、无链接的独占副本根内直接删除，拒绝根本身及外部路径。
- **外部二进制惰性/容错**：FFmpeg、7-Zip 可能缺失，代码需有回退与 `logger.warning`（见 `ArchiveHandler._find_7z`）。
- **重型依赖惰性导入**：`onnxruntime` 只能在真正用到封面查重时导入；工作流在复制前准备模型，初始化失败不处理来源。
- **日志用项目 logger**：`from koma.utils import logger` 或 `logging.getLogger(__name__)`，不要在库代码里 `print`（ruff T20 会拦）。
- **注释/文档用中文**：现有代码注释、docstring、UI 文案均为中文，保持一致。

## 过滤规则语义

- `misc_whitelist` 按完整文件名、不区分大小写匹配，保留 `comicinfo.xml`、`readme.txt` 等非图片文件。
- 扫描清理只在目录/归档内容内按图片扩展名和 `misc_whitelist` 判断文件：非图片且不在白名单中的文件为垃圾。目录不因名称被整体判垃圾；归档格式由扫描选项单独处理。普通重命名、转换、装订和归档打包不应用这条清理规则。
- 已有配置中的旧 `system_junk` 键会被忽略；新配置不再写出该键。
- **`qr_whitelist`**（二维码白名单）：按二维码 URL 的 **host 域名**匹配（主域或子域），**不是子串匹配**（见 `ImageProcessor._is_whitelisted`）。子串匹配会误放行
  `https://notpixiv.net/ad` 和 `https://evil.com/?ref=qq.com` 这类绕过，别改回去。
  该列表有**三处副本**：`config.py` 的 `ScannerConfig` 默认值、`config.toml.example`、
  用户的 `config.toml`（后者会覆盖前者，改默认值对已存在配置文件的环境不生效）。
  `tests/test_config.py` 有防漂移用例，改动务必同步。
- 图片扩展名由 `[extensions].convert` 与 `[extensions].passthrough` 共同定义；新增格式时检查设置与示例文件。

## 测试与覆盖率

- 测试以**小而精**为准：优先保护 `core/` 业务结果和真实工作流程，不以覆盖率、测试数量或逐行覆盖为目标。
- 新增测试前先明确它能拦住什么用户可见的错误；优先在现有测试中补一个代表场景，不按每个实现文件拆测试文件，不为每个 `raise`、`if/except` 穷举用例。
- 重点保留：核心算法与模型路由、目录/归档的输入输出、来源映射与报告、取消/失败恢复、不覆盖已有文件和来源保护。安全边界及已发生的数据丢失风险不能为减量而删。
- UI 自动测试**非必要不写**；按钮文字、标签、布局尺寸、控件数量等人工一眼可见的内容不做断言。仅在任务调度、取消、关闭等交互存在难以人工稳定复现的回归风险，且 core 测试无法覆盖时保留最小用例。
- 不测试源码文本、固定许可/资源清单文案、无行为意义的默认值、内部调用接线、简单字段赋值或裸“不抛异常”；配置测试关注实际加载/保存与升级后可读，而不是照抄默认配置。
- 同一契约在最合适的一层验证；跨层只保留能发现参数丢失、结果误报等集成问题的流程用例，不重复排列输入组合。重复场景用少量参数化合并，辅助夹具服务于可读性，不为测试再造框架。
- 测试使用小数据、隔离外部依赖，保持确定性；真实模型/GUI 冒烟按实际改动定向进行，不把联网、GPU、耗时基准和截图验收塞进常规单测。
- 覆盖率故意排除 `main.py`、`utils.py`、`__init__.py`、`ui/*`（见 `pyproject.toml`）；不为补覆盖率添加测试，也不要求 100% 覆盖。
- `conftest.py` 提供 fixture：`global_config`、`ext_config`、`scanner_config`、
  `converter_config`、`dedupe_config`、`mock_image_processor`。
  写 `core/` 测试时优先用 `mock_image_processor`（默认：非动图、非灰度、无二维码），
  避免真的去解码图片。
- 新增或修复 core 行为时，仅补能证明关键结果或回归风险的必要测试；已有用例覆盖该契约就复用，不因增加分支机械补测试。
- `pytest` 的 addopts 自带 `--cov=koma`，所以跑单个测试文件也会做全量覆盖率统计（比预期慢），
  只验证逻辑时加 `--no-cov`。
- 测试一律用 `tmp_path` 造数据，**不要依赖 `data/` 目录**：它在 `.gitignore` 里，
  是开发者本地手工验证用的语料，不随仓库分发，CI 上不存在。
- 涉及文件名/路径的改动注意 Unicode 与 Windows 长路径（真实场景含大量 CJK 文件名）。

## 代码风格

- 遵循 `ruff` 规则集（E, W, F, I, B, C4, UP, N, SIM, RUF, T20），`line-length = 88`。
- 提交信息遵循 **Conventional Commits**（commitizen，`cz check` 在 pre-commit 校验）：保留 `feat` / `fix` 等类型及可选 scope，标题说明和正文使用中文，例如 `fix(qt): 修复深色标题栏`。
- **`CHANGELOG.md` 由 `uv run cz bump` 自动生成和更新，不手工编辑，也不提前添加未发布条目。** 功能与修复说明写入中文提交信息，由 Commitizen 在版本发布时汇总。
- 类型注解：公共函数尽量补全注解，`Optional` 接收者解引用前先收窄。
- ⚠️ **`.md` 里的 Python 代码围栏会被 ruff 格式化**。ruff 只解析语言标注为 `python` 或 `py`
  的围栏；标注为 `bash`、`text`，或完全不写语言标注的围栏，都不受影响。
  一旦标注成 Python 却没按 ruff 的格式写，`uv run ruff format --check` 会报 `unformatted`，
  **CI 直接失败**。写法二选一：按 ruff 格式化，或改用非 Python 的语言标注。

## AI 协作资产

- `AGENTS.md`（本文件）是**唯一事实来源**。`.github/copilot-instructions.md` 只做指针，
  **不要在里面重复内容**，否则两处会漂移。
- `.github/skills/code-review/SKILL.md`：结构化代码评审流程。报告格式固定为
  **阻断问题 / 警告 / 小建议**，每条带 `file:line` + 修复建议，正文中文，
  末尾附「检查结果」与结论。
  该 skill 第 2 步依赖 Pylance MCP（`mcp_pylance_mcp_s_pylanceLSP`）；**未配置时跳过该步即可**，
  不要因为拿不到诊断就跳过整个流程。

## 提交前自检

1. `uv run ruff check .` 与 `uv run ruff format --check .` 均通过
2. 受影响的 core 及调用流程定向测试通过；不为纯文案/布局改动扩充单测，不把全量测试与覆盖率作为每次小改动的固定开销
3. 若改动了文件删除/重命名/移动/覆盖逻辑：走查失败路径，确认不会残留导致数据丢失的状态
4. Qt worker 不访问控件；关闭等待审核/文件事务安全结束，不在 GUI 线程 wait/join，不强杀子进程。
5. 若新增了 `.md`：确认语言标注为 `python` / `py` 的代码围栏符合 ruff 格式
