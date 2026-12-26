# 翻越围栏检测训练软件 2.3

《工程案例》项目 2。延续原 Qt/C++ 训练软件，加入单类别 YOLO 图形化标注，并用菜单、工具栏和状态栏串起标注、训练、量化、检测与业务数据。使用 Qt 6 Widgets／C++17、Python、Ultralytics YOLO11n、ONNX Runtime 和 SQLite。

## 增强训练与复测

单图检测支持实时阈值、镜像复检与暗图补偿。增强模型和课程模型可在本地包切换。源码仓库不分发训练图、权重或含照片的交互页，独立构建时请自行选择权重和数据集。实验复现脚本依赖原划分和权重，见 [增强训练](docs/增强训练.md) 与 [画质测试](docs/画质复测.md)。

## 启动

1. 准备 64 位 Python 及项目列出的依赖，运行 `python -m pip install -r requirements.txt`。
2. 按下文从源码构建。完成后可双击根目录的 `启动软件.bat`。
3. 使用标注页打开 `demo/synthetic`，体验绘框和标签保存。检测与量化可在界面选择已训练的 YOLO 检测权重。训练至少需要两组带标注的原始图片，按自己的 YOLO 数据集目录选择。

若使用虚拟环境，在启动前设置 `CLIMBTRAINER_PYTHON` 为解释器路径。数据集目录可通过 `CLIMBTRAINER_DATASET` 指定。

## 验收操作

| 页面 | 操作 | 输出 |
| --- | --- | --- |
| 图像标注 | 打开数据集或导入图片，拖动画框。单击目标框可选中，Delete 删除，Ctrl+Z 撤销，Ctrl+S 保存 | 邻近 labels 目录的 YOLO 标签，SQLite 标注事件 |
| 模型训练 | 选择自己的 YOLO 数据集及 PT 初始权重；CPU 冒烟测试用 320、批量 2、1 轮 | PT、划分文件、训练日志和各轮验证指标 |
| 模型量化 | 选择训练得到的 PT，导出尺寸选 640 | FP32 和动态 INT8 ONNX，体积对照及 CPU 校验 |
| 检测与评估 | 选择模型和待测图像；验证集对比使用同尺寸模型对 | 预览、框、置信度、时延、mAP 和 JSON |
| 业务数据 | 打开数据集或某类任务页，选中记录查看摘要 | 数据集登记及训练、量化、推理历史 |

仅标注 `0 climbing` 类。目标框坐标按原图尺寸归一化。保存空标签代表已确认无目标。可导入新的图像到空目录，系统创建 YOLO 目录，训练前至少需要两组带目标框的图片。由同一原图增强的文件尽量保持原有文件命名，以供训练划分识别。

## 从源码构建

使用配套的 Qt、MinGW、CMake 和 Ninja，课程环境是 Qt 6.12 和 MinGW 13.1。工具安装在其他目录时修改路径或为构建脚本传参。

```powershell
.\build.ps1
```

构建脚本输出 `cpp_qt_app/build/ClimbTrainer.exe` 并部署所需 Qt 运行库。程序支持已存在的 `business.sqlite3` 并补充新表。数据库可通过 `CLIMBTRAINER_DB` 单独指定。模型与预览文件存储在工程目录，复制业务库时也要保留所需产物。原库历史补录命令：

```powershell
python py_scripts/history_script.py recover --db data/business.sqlite3 --archive-root .
```

## 源码、数据与文档

- `cpp_qt_app` 为 Qt 源码，`py_scripts` 为训练、导出、推理和历史管理。
- [数据库建表及初始数据](db/schema.sql)和 [ER 图](docs/er-fence.svg)。admin 是单机本地操作员的初始记录，标注保存留存操作者、数据集、图像、框数和时间。
- [演示步骤与实测条件](docs/演示与验收.md)，实测数据见 `docs/verification.json`。
- `demo/synthetic` 包含用于标注演示的示意图与 YOLO 标签。示例图由原项目使用 ImageGen 生成。

## 历史库升级

更新前请备份 SQLite 业务库和模型目录，并结束旧版任务。首次由 Python 打开旧库时，在同一事务中拆分历史任务结果并将 user_version 设为 2。模型产物按任务和格式唯一存储，推理明细按任务和序号存储。任务概览仅保留运行目录、输入信息等任务级属性。历史视图按需读取关联表并组装详情，外部模型文件不移动。

在项目根目录运行 python tests/test_store.py -v 可复验迁移、重复导入、详情查询、写入回滚与重试。此测试仅使用 Python 标准库和临时数据库。

## 最新演示

[查看更新版视频](../../releases/tag/v2.3-demo)
