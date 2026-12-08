# YoloAnnotationTool

一套 Windows 下的 YOLO 数据标注流水线：从「视频抽帧 → 批量预标 → 人工标注 → 拉伸 → 划分 train/test → 打包」全部串在一个菜单式脚本里。

为标注员/测试岗设计，不需要记命令：`python pipeline.py` 出菜单，按步骤走。

## 环境

- Windows 10/11，Python 3.10 ~ 3.13（建议 3.12）
- 依赖：`python -m pip install -r requirements.txt`
- 模型自备（`.pt` 或 `.onnx`），仓库不含权重文件

## 快速开始

```bash
git clone https://github.com/ivitan/YoloAnnotationTool.git
cd YoloAnnotationTool
python -m pip install -r requirements.txt

copy config.example.yaml config.yaml   # 首次：复制模板当配置
python pipeline.py                     # 出菜单，选 S 改配置，再按阶段跑
```

也可以单步跑，不经过菜单：

```bash
python pipeline.py --list                              # 看所有功能编号
python pipeline.py --step 2.4                          # 只跑 json -> YOLO txt
python pipeline.py --step 3.1 --resize-dry             # 只扫描哪些目录需要拉伸
python pipeline.py --step 1.1                          # 只导出 ONNX
python pipeline.py --step 4.1 --apply --yes            # 真正划分 train/test，不问确认
```

## 菜单结构

| 组 | 功能 |
|---|---|
| 1 检测模型转成 yalm | 1.1 导出 ONNX（YOLOv5 pt → onnx）· 1.2 校验与 pt 一致性 · 1.3 交付物验收 |
| 2 预标流程 | 2.1 生成 X-AnyLabeling yaml · 2.2 批量预标 · 2.3 导出 ONNX（YOLOv8）· 2.4 json → YOLO txt（兜底） |
| 3 图片变换 | 3.1 批量拉伸到 1920×1080（自动挑非目标尺寸）· 3.2 单目录拉伸 |
| 4 分类脚本 | 4.1 划分 train/test（先演练）· 4.2 校验划分结果 |
| 5 打包 | 5.1 整理 YOLO 目录 + zip + 对账 |

`X.0` 跑整组，`A` 跑全流程，`S` 看/改配置，`Q` 退出。

## 几个设计取舍

- **json 不进 yolo 包**：打包只复制 `.jpg` → `images/`、`.txt` → `labels/`。json 是 X-AnyLabeling 的工程文件，留在源目录，不参与训练。
- **类别清单可分场景多份**：`cabin_id.txt`、`xxx_id.txt` 各自放好，2.4 会按这批标注的标签自动认对得上的那份；多份顺序冲突时会拦下来让选，不静默错位。
- **拉伸不改标注**：4:3 → 16:9 纯拉伸，YOLO 归一化坐标不变，txt 无需重算。
- **先演练再执行**：4.1 默认只打印统计不动文件，确认后加 `--apply`；`--yes` 跳过逐目录确认。

## 视频抽帧工具（exe）

长视频按时间段切成帧序列，输出的目录结构可以直接接阶段 3（拉伸）/ 阶段 4（划分）/ 阶段 5（打包）。免安装，不需要 Python 环境。

**[下载 VideoFrameExtractor.exe](https://github.com/ivitan/YoloAnnotationTool/releases/latest/download/VideoFrameExtractor.exe)** — 即「视频抽帧工具」，Windows 10/11 x64，63.8 MB

```
SHA256  daa7e5c83fbc4b1593f1eb066a4fd6241dcd33a698fc837d74916a18fe6eed58
```

GitHub 的附件文件名不支持中文（会被改成 `default.exe`），所以发布里叫 `VideoFrameExtractor.exe`，下载后改名成 `视频抽帧工具.exe` 放回工具目录，菜单里按 `V` 就能直接启动。

## 目录

```
pipeline.py                    主入口（菜单 + 命令行）
使用流程文档.md                 完整操作手册（配置项、各阶段细节、排错）
config.example.yaml            配置模板（复制为 config.yaml 用）
requirements.txt               依赖清单
检测模型转成yalm/               pt -> onnx 导出 / 校验 / 验收
预标流程/                       onnx -> 模型 yaml / 批量打标 / v8 导出
分类脚本/                       train-test 划分与校验
图片变换脚本（19201080）/        批量拉伸（含对账）
```

## 仓库里没有什么

`*.pt`、`*.onnx`、`config.yaml` 不入库（见 `.gitignore`）：模型权重需自备，配置从 `config.example.yaml` 复制一份改。

`视频抽帧工具.exe` 体积 64MB，放在 [Releases](https://github.com/ivitan/YoloAnnotationTool/releases) 里下载，不进 git 历史。

## 文档

详细用法见 [使用流程文档.md](使用流程文档.md)：36 项配置说明、各阶段逐步操作、多场景类别清单处理、常见报错。
