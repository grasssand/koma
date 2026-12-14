# KOMA - 漫画工具箱
---

KOMA 是一个专为本地漫画/同人本收藏者设计的整理工具。集成了去广告、格式转换、高清放大、重命名整理、归档查重以及合集装订功能，支持自动化工作流，旨在让您的本地漫画库井井有条。

## ✨ 功能

#### 1. 🎉 可视化工作流
整合以下功能作为节点，一键完成漫画整理。

#### 2. 🧹 扫描清理
递归扫描清除文件夹和归档里的广告图片和垃圾文件，可自定义广告图和保留白名单文件。

- **去广告**：使用 WeChatQRCode 检测漫画尾部二维码，保留白名单域名；自定义图库仅匹配首两张、末三张图片，经过哈希召回与图像结构核验。
- **杂项清理**：扫描清理将非图片且不在杂项白名单中的文件列为垃圾；
- 可先审核再执行，也可启用自动清理。审核确认删除后删除原文件到回收站，可自行选择恢复。

#### 3. 🛠️ 重命名
将文件夹内图片按自然顺序重命名为 `000, 001, 002, ...`；可自定义文件名前缀和起始编号。

#### 4. 🎨 格式转换
基于 [FFmpeg](https://ffmpeg.org) 多线程转换。

- **AVIF**
    - SVT-AV1: 编码速度快，适合批量处理
    - AOM-AV1: 参考级编码器，编码速度稍慢，质量体积可能略好于 SVT-AV1
- **WebP**: 有损漫画默认使用绘图预设（`drawing`），固定压缩等级 4。无损模式（包括质量 100）不使用图像预设，防止预设覆盖无损设置。
- **JPEG XL**: 支持保留 8／16 位解码像素和透明通道的无损编码，不保证恢复原文件字节或全部元数据。
- **高位深降位**: 超过目标能力时自动降位（WebP 8 位、AVIF SVT 10 位、AOM 12 位、JXL 16 位），保留透明通道。成功产物标明降位说明并写入日志和 CSV 。
- **可视化报告**: 任务结束后生成 CSV 统计报表，详细列出压缩率和体积变化。

#### 5. 🔍 高清放大
自动识别漫画的黑白／彩色页类型，分别使用所选模型进行 2× 或 4× 高清化。

- [MangaJaNai](https://github.com/the-database/MangaJaNai/releases/tag/1.0.0): 适合黑白漫画，侧重线条、文字和网点的放大。
- [IllustrationJaNai v3 denoise](https://github.com/the-database/MangaJaNai/releases/tag/3.0.0): 适合彩色插画和漫画彩页，去噪版侧重减轻噪点与网纹，画面可能更干净，也可能损失细小纹理。
- [IllustrationJaNai v3 detail](https://github.com/the-database/MangaJaNai/releases/tag/3.0.0): 适合彩色插画和漫画彩页，保细节版更侧重线条与纹理，相比去噪版可能保留更多噪点。
- [Real-CUGAN](https://github.com/nihui/realcugan-ncnn-vulkan): 适合动漫插画与漫画，侧重线条和色块的放大。
- [waifu2x](https://github.com/nihui/waifu2x-ncnn-vulkan): 适合动漫风格的插画与漫画，侧重较平滑的线条和色块。20250915 版在 CPU 模式下可能崩溃。

#### 6. 📚 归档查重
多个路径内递归扫描所有文件夹及压缩包，找出重复文件。

- 支持从文件名提取 `[社团 (作者)] 作品 (系列) ...`等信息，比对查重
- 支持按封面相似度生成候选；相似度阈值不是重复概率，封面相同也不代表正文相同。
- 可先审核再执行；自动清理按每相似组仅保留最新项。

#### 7. 📖 合集装订
将散乱的单张图片，单话文件夹、压缩包“装订”成整洁的合集。

- 可视化排序：支持拖拽排序，自由调整卷/话顺序。
- 重命名：自动将文件按顺序重命名，可自定义文件名前缀和起始编号，跨文件夹合并。

## ⚙️ 配置
示例配置参考 [config.toml.example](./config.toml.example)。

程序优先读取 `KOMA_CONFIG` 环境变量指定的 TOML 文件；否则依次从一下目录中查找 `config.toml` 配置文件：

- 用户配置目录（`~/.config/koma/`，或 `$XDG_CONFIG_HOME/koma/`。若未在这三个目录找到配置文件，则在此目录新建配置文件夹）
- 程序所在目录
- 当前工作目录

工作流定义保存在配置目录的 `workflows/<工作流名称>.json`。

## 🚀 安装与运行

#### 方式一：下载可执行文件（推荐普通用户）
前往 [Releases](https://github.com/grasssand/koma/releases) 页面下载最新的 `Koma-Windows.zip`，解压即用。

**格式转换**使用前请确保安装 `ffmpeg.exe` 且编译时开启 `--enable-libsvtav1`，`--enable-libaom` (avif 格式需要)，`--enable-libjxl` (jxl 格式需要)，`--enable-libwebp` (webp 格式需要)；或者下载完整内置 `ffmpeg` 的 Full 版本 `Koma-Windows-with-FFmpeg.zip`

**高清放大**使用前按需下载模型和运行环境，程序提供内置下载和安装，或自行下载并解压放入对应文件夹内。

#### 方式二：源码运行（开发人员）
本项目使用 uv 进行依赖管理。
1. 克隆本仓库
```bash
git clone https://github.com/grasssand/koma.git
cd koma
```
2. 安装依赖并运行
```bash
uv sync
uv run koma
```
3. 开发、测试与构建
```bash
# 安装开发依赖
uv sync --all-groups

# 运行所有测试
uv run pytest

# 使用 PyInstaller 打包为单文件 exe
uv run pyinstaller build.spec
```

## 📄 开源协议 (License)

本项目源码采用 **MIT 协议** 开源。

### 第三方组件说明
本工具集成了以下开源组件，其版权归原作者所有，请遵循相应协议使用：

- **FFmpeg**：图像格式转换核心 (LGPL v2.1+ / GPL v3)。Lite 版不内置 FFmpeg，其它构建须按实际发行包及编解码库核对许可。
- **7-Zip**：归档解压支持，保留其 LGPL、BSD 条款及 unRAR 限制。
- **OpenCV & WeChatQRCode**: 二维码识别 (Apache 2.0)
- **PySide6 / Shiboken6 / Qt 6** 用于构建 Qt Widgets 界面。Koma 按 LGPLv3 使用相应的动态库。详见[源码获取、替换与重新链接说明](./src/koma/resources/licenses/Qt-NOTICES.txt)和[许可原文及组件署名](./src/koma/resources/licenses/THIRD-PARTY-NOTICES.txt)。
- **[MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiCLI)** & **[animejanai-inference](https://github.com/the-database/animejanai-inference)**：按需下载的独立 GPU 推理程序，采用 GPL v3。固定版本、运行库来源和许可见程序资源 [upscale/cli-runtime.json](./src/koma/resources/upscale/cli-runtime.json)、[upscale/cli-NOTICES.txt](./src/koma/resources/upscale/cli-NOTICES.txt) 及 [upscale/mangajanai-cli-GPL-3.0.txt](./src/koma/resources/upscale/mangajanai-cli-GPL-3.0.txt)。
- **[realcugan-ncnn-vulkan](https://github.com/nihui/realcugan-ncnn-vulkan)** & **[waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan)** 按需下载的高清放大命令行工具，均采用 [MIT 许可](./src/koma/resources/upscale/ncnn-MIT-LICENSE.txt)（Copyright © 2019 nihui）。

> **免责声明**
> 本工具仅供个人学习与本地文件整理使用。软件按“原样”提供，不提供任何明示或暗示的保证。在使用本工具处理重要数据前，建议做好备份。
