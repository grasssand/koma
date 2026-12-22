# Koma 项目指南

## 项目简介

KOMA 是一个**本地漫画/同人本整理工具**（GUI 桌面应用）。核心能力：

- **扫描清理**：识别并剔除尾部广告二维码（WeChatQRCode）、清理 `.url`/`.txt`/`Thumbs.db` 等杂项
- **重命名**：文件夹内图片按自然顺序重命名为 `000, 001, ...`
- **格式转换**：基于 FFmpeg 多线程转 AVIF (SVT/AOM) / WebP / JPEG XL，生成 CSV 压缩率报告
- **高清放大**：自动判别黑白／彩色页，分别使用固定模型；支持预览、模型管理和工作流节点
- **归档查重**：递归扫描文件夹与压缩包，按文件名正则 + 封面相似度查重
- **合集装订**：把散图/单话文件夹/压缩包"装订"成合集，支持拖拽排序

> ⚠️ **最高优先级规则**：本工具会**删除、重命名、移动、覆盖用户文件**。
> 任何涉及文件变更的改动，必须先读下面的《文件操作的失败路径》一节。
> 中途失败会残留部分状态并导致用户数据丢失的改动，一律视为**阻断问题**。

## 技术栈

- **语言**：Python `>=3.12,<3.15`（`.python-version` 为 3.14）
- **依赖管理**：`uv`（src 布局，`pythonpath = "src"`）
- **GUI**：PySide6-Essentials / Qt Widgets，Rosé Pine 浅／深主题基于 Fusion，原生 URL 路径拖放
- **图像处理**：OpenCV、Pillow、`onnxruntime`（封面相似度查重和高清放大 CPU 后端）、`natsort`（自然排序）
- **外部二进制**：FFmpeg（格式转换）；7-Zip（非 ZIP 归档）；MangaJaNaiCLI（JaNai GPU / DirectML）；Real-CUGAN、waifu2x 的 NCNN CLI（Vulkan / `-g -1` CPU）
- **高清放大资源**：固定推理资源目前只声明 Windows x64；模型按需管理在配置目录 `models/upscale/`，共享 GPU 运行库在 `models/runtimes/`；预览和下载缓存放系统临时目录，不放配置根或漫画来源中
- **安全删除**：`send2trash`（进回收站，非 `os.remove`）
- **Lint/Format**：`ruff`（pre-commit hook，`line-length = 88`）
- **测试**：`pytest` + `pytest-cov`（addopts 自带 `--cov=koma`）
- **构建**：`uv build`（wheel）、`pyinstaller build.spec`（单文件 exe）

## 常用命令

```bash
uv sync --all-groups                  # 新环境或依赖变更后同步运行 / 开发依赖
uv run --no-sync koma                 # 在已同步环境启动 GUI
uv run --no-sync pytest               # 全部测试（含覆盖率）
uv run --no-sync pytest tests/test_renamer.py --no-cov -q
uv run --no-sync ruff check .         # lint
uv run --no-sync ruff format --check .
uv run --no-sync cz bump              # 版本号 + 自动生成 changelog
uv build                              # 打 wheel
uv run --no-sync pyinstaller build.spec  # 打单文件 exe
```

### 排障

- **`uv run` 默认会先同步项目环境**：在已有环境中运行检查和提交钩子时使用
  `uv run --no-sync`，避免 uv 在 GUI 仍占用 Qt DLL 时尝试卸载／替换依赖。
  `ruff`、`pytest`、`pyinstaller`、`commitizen` 属于 `dev` 依赖组；除非有明确依赖变更，
  不要为运行工具重复执行 `uv sync`。依赖确实变更时按项目流程更新并保留相应 `uv.lock`。
- **配置原位写入**：`ConfigManager.save()` 直接打开现有 TOML 写入，以保留 Scoop `persist` 配置文件的硬链接身份；不要改回临时文件加 `os.replace`。配置根可以是链接目录的目标；内部受管路径仍要防止链接逃逸。程序启动、切页、运行工具、预览、管理模型均不得隐式保存全局配置；只有设置页明确点击“保存设置”才持久化。
- **运行日志**：默认写到 `<配置目录>/logs/koma.log`（`RotatingFileHandler`，2MB × 3 备份），
  由 `[app].enable_file_log` 控制，可在 设置 → 常规 里关闭且**立即生效**
  （见 `utils.setup_file_logging` / `remove_file_logging`）。打包版是 `console=False`，
  stdout 无效，排查问题应看这个文件。

## 项目模块地图

```
src/koma/
├── main.py              # 唯一入口：加载配置/日志后惰性启动 Qt
├── config.py            # GlobalConfig / ConfigManager / 配置 dataclass / TOML 模板
├── utils.py             # 全局 logger 入口
├── core/                # 不依赖 Qt 的业务逻辑、结果契约与文件安全
│   ├── scanner.py / image_processor.py  # 扫描分类、广告二维码与图像属性
│   ├── renamer.py / converter.py        # 安全重命名、FFmpeg 转换与逐文件结果
│   ├── command_generator.py             # FFmpeg 参数生成
│   ├── deduplicator.py / duplicate_verification.py / image_matching.py
│   │                                    # 文件名与封面查重
│   ├── binder.py / archive.py           # 合集装订、安全归档读写与成员映射
│   ├── cleanup.py / selection.py        # 审核清理、实体合并与跨组删除保护
│   ├── file_safety.py                   # 安全路径、暂存、独占发布与输出命名
│   ├── task.py / results.py / report.py # 任务取消、结果契约、CSV
│   ├── operation_models.py / operations.py # 工具参数、配置快照与操作服务
│   ├── upscale/                          # 固定清单、模型库、GPU/CPU 后端、逐页处理、预览
│   │   ├── catalog.py / models.py        # 资源清单与模型下载、占用、删除
│   │   ├── engine.py / cli.py / runtime.py / devices.py # 推理后端与设备／共享运行库
│   │   ├── source.py / processor.py      # 只读来源清单、高清化与安全发布
│   │   └── preview.py                    # 随机样本、缓存引用、对比快照与导出
│   └── workflow/                         # 严格 schema、输入展开、节点执行与统一结果映射
├── ui/                  # Qt Widgets 唯一界面
│   ├── app.py / tasks.py                 # 主窗口、唯一串行 QThread 与任务列表／日志
│   ├── forms.py / widgets.py / preview.py # 共用控件、路径与异步图片解码
│   ├── upscale.py                         # 模型／运行库管理和预览对照窗口
│   ├── pages/                             # 六个独立工具、工作流、设置与关于
│   └── workflow/                          # 单链图元、编辑器与撤销栈
└── resources/           # 7z、ONNX 二维码资源、高清模型清单与第三方许可
```

`tests/` 按核心契约组织而不是强求与每个实现文件一一对应：包括扫描、转换、重命名、查重、装订、归档、
配置、文件安全、任务、操作服务、工作流，以及 `test_upscale_engine.py`、
`test_upscale_models.py`、`test_upscale_processor.py`、`test_upscale_preview.py` 等高清放大核心用例。

## 架构约定

- **core 与 Qt 分离**：`core/*` 不依赖 Qt，只做纯逻辑，单测保持 GUI-free；界面通过 TaskManager → OperationService/WorkflowRunner 调用。
- **配置经 `GlobalConfig` 传递**：core 服务接收配置快照与依赖，不直接读全局单例。`config_dir` 是模型、运行库、工作流和日志等应用数据的共享根；用户可将配置目录本身放在链接／junction 目标上，但模型、缓存、工作流等受管子路径必须拒绝链接穿越。
- **配置只在用户明确保存时落盘**：常规工具和高清放大任务使用内存参数快照；设置页仅在点击“保存设置”后调用 `ConfigManager.save()`。勿因启动、预览、切页或任务运行而保存。
- **配置文件保持原位写入**：`_write_config()` 直接写现有 TOML，保留 Scoop `persist` 硬链接；不要恢复临时文件加替换的写法。
- **顺序一律用 `natsorted`**：图片/文件排序用 `natsort.natsorted`（自然序，`2 < 10`），不要用裸 `sorted`。
- **生成输出路径复用公共方法**：使用 `file_safety.output_directory()` / `output_name()`；重名用 `available_directory()`，不各自拼出相似但不一致的规则。日志与 CSV 的文件路径统一写 POSIX `/` 分隔。
- **删除边界**：独立工具用户文件用 `send2trash`；工作流只允许在本次拥有、无链接的独占副本根内直接删除，拒绝根本身及外部路径。
- **外部二进制行为明确区分**：缺少 FFmpeg 时格式转换应报清楚错误；ZIP 可按既有路径使用 Python 原生处理，RAR／7z 等非 ZIP 格式需要 7-Zip，不得假报成功或泛化为可回退。
- **ONNX Runtime 按需使用**：用于 CPU 高清放大和封面相似度查重；高清 GPU 推理走受管 CLI，不为它额外叠装另一套同命名空间的 ONNX Runtime。
- **日志与结果**：任务列表只显示六个独立工具和工作流；预览读取／推理及模型下载、更新、删除写入任务窗口日志。下载进度留在管理器，不逐块写日志；每项操作只记必要的摘要，避免管理器和 runtime 重复记录。日志／CSV 记录遍历到的图片与被跳过的非图片／非白名单文件；归档只记录成员，不把归档本身伪装成图片。跳过原因写入信息而非错误；保留有效的逐页、归档和后端诊断日志。
- **工作流契约**：现行 schema 为 2，严格拒绝未知版本／字段；高清放大节点为 `upscale`，设备、模型、倍率、网络、降噪为节点参数，归档展开和白名单由输入节点控制。保留原始来源映射与单一最终 CSV；PNG 变大不代表失败或压缩异常；未明确要求时不增加 schema 迁移或兼容层。
- **工作流高清批次与空间**：启动时按整条节点链统一估算预计结果与处理时的额外空间；运行中仍检查即将新增的占用，不逐本重复预检提示。相邻漫画可在受限窗口内共享高清放大批次，但各本后续重命名、打包、来源映射与最终 CSV 必须保持独立；无高清节点的工作流仍按原有逐本读取和回收规则运行。
- **Qt 线程边界**：唯一 `TaskManager` 串行处理文件任务、模型操作与推理；worker 不访问控件，图片后台解码只生成独立 `QImage`，`QPixmap` 和控件仅主线程操作。不得另起无人管理的推理／下载线程或并行占用同一 GPU。
- **注释/文档用中文**：现有代码注释、docstring、UI 文案均为中文，保持一致。
- **面向用户的文案说人话**：界面提示、弹窗、日志和使用说明应直接说明“正在做什么、结果在哪里、用户需要做什么”。不用“安全边界”“发布”“独占副本”“终态”等实现术语解释普通操作；例如取消时写“停止处理，保留已经完成的图片”“正在取消，请稍等片刻”。必须交代限制时，用用户能理解的具体情况说明，不堆技术名词。

## 文件操作的失败路径

本节约束所有会创建、覆盖、删除、重命名或移动用户文件及受管资源的改动；提交前必须逐条走查成功、异常、取消和发布失败路径。

- **来源只读**：转换、高清放大、归档读取和工作流先验证来源，再写入独立暂存／工作副本；不得让 FFmpeg、NCNN CLI、模型管理或归档工具直接覆盖、删除或重命名来源。
- **新目录绝不合并或覆盖**：目标名用 `output_directory()`／`available_directory()` 生成；完整准备并验证后使用 `probe_directory_publication()` 与 `publish_directory_no_replace()` 独占发布。目标已存在、权限不足或文件系统不支持时应失败，保留既有目录，不能改用会覆盖的 `os.replace()`。
- **文件原子写入有明确范围**：`atomic_output()` 仅适用于允许替换的单文件；不能用它发布整本漫画目录。已有用户文件需要编号时使用 `move_no_replace()`／既有编号规则，不覆盖。
- **工作区和回滚**：暂存目录应与发布目标同卷；中途失败清理本次拥有的暂存，不碰用户已有内容。若因恢复失败必须保留工作区，返回可定位的恢复路径并记录日志；不得把部分目录伪装成已成功发布。
- **取消与提交边界**：在可安全中断的文件／页／批次边界调用 `TaskControl.checkpoint()`；不强杀 FFmpeg。高清放大取消时终止本任务持有的推理 CLI，worker 等待进程退出后再清理暂存，不再收集后续结果；独立工具保留取消前已接收并校验的图片和归档，未完成的漫画文件夹和未完成归档的已完成页使用“(未完成) 书名”目录，工作流仍清理未发布副本。其他操作发布前取消不留下公开半成品；已完成不可逆发布后不得把结果谎报为未发布或自动删除用户结果。
- **重命名与删除**：重命名沿用两阶段暂存和回滚；独立工具删除用户数据使用 `send2trash`。工作流直接删除只限本次创建、经过所有权验证的独占副本，不能删除输入、外部路径、根目录或经链接到达的目标。
- **归档失败**：校验路径穿越、链接、加密和归档成员冲突；提取失败不发布输出。Python 原生归档只用于项目明确支持的格式，不把缺少 7-Zip 的情况吞掉或误报成功。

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
  `converter_config`、`dedupe_config`、`mock_image_processor`。有些目录用例另有
  `directory_link` 等平台条件 fixture；新增 fixture 前先查现有测试夹具与平台限制，别重复造一套。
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

1. 在已有环境使用 `uv run --no-sync ruff check .` 与 `uv run --no-sync ruff format --check .`；
2. 受影响的 core 及调用流程定向测试通过；不为纯文案/布局改动扩充单测，不把全量测试与覆盖率作为每次小改动的固定开销
3. 若改动了文件删除/重命名/移动/覆盖逻辑：走查失败路径，确认不会残留导致数据丢失的状态
4. Qt worker 不访问控件；关闭等待审核/文件事务安全结束，不在 GUI 线程 wait/join；仅高清放大推理 CLI 可在取消时终止，退出和文件清理由 worker 完成。
5. 若新增了 `.md`：确认语言标注为 `python` / `py` 的代码围栏符合 ruff 格式
