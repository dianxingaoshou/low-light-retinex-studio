# 课程项目提交验收

**项目题目**　基于自适应Retinex与轻量 CNN 的低照度图像增强及离线文字识读系统

2026 年 12 月 7 日，从课程最终 ZIP 重新解压，在 64 位 Windows 上使用包内 Python、Qt 和本地 OCR 组件完成验收。项目源码、算法与发布权重来自同一份源码快照。 [源码提交 `cbdcd60`](https://github.com/dianxingaoshou/low-light-retinex-studio/commit/cbdcd60b27142f96fc39f53c517556ce55e48ebf)

## 离线运行、识读与报告

| 验收项目 | 实际检查与结果 |
| --- | --- |
| 桌面启动和导出 | 载入窗边短曝光样例，完成原尺寸自动增强，导出增强图、预设与指标。 |
| 英文框选识读 | 拖动框选车库样例的出口牌，点击「识读选区」。包内 Tesseract 首轮给出低置信读法，系统采纳 PP-OCR 给出的 `EXIT`。 |
| 离线报告 | 用 Edge 离线打开包内报告，32 张图片、30 张表格及公式均正常加载，目录可跳转至第 8.9.4 节。 [报告验收截图](report-offline.png) |

![桌面端框选车库英文出口牌后，识读弹窗显示 EXIT](ocr-exit.png)

## 实拍重训与发布权重校验

先校验包内 1,066 张训练与验证图片的 SHA-256，再用随包脚本依次跑完两项训练，耗时约 2 分 7 秒。

| 模型 | 训练 / 验证 | 运行 / 选中轮次 | 日志 |
| --- | ---: | ---: | --- |
| 曝光 CNN | 403 / 82 对 | 32 / 20 | [曝光 CNN 完整训练日志](exposure-training.txt) |
| 区域去噪 CNN | 439 / 94 对 | 51 / 41 | [区域去噪 CNN 完整训练日志](regional-denoise-training.txt) |

重训模型写入 `training/outputs/` 的独立目录。原始两份模型及曝光约束文件训练前后的 SHA-256 一致，两份新权重的 SHA-256 也分别与发布权重一致。校验记录中的 ZIP 哈希对应附入验收材料前实测的课程包。 [权重与提交包核对记录](training-verification.json)

## 查看和使用项目

在线可从项目 README 进入课程报告、源码和复现实验。下载源码可点击 GitHub 的 **Code → Download ZIP**，也可使用 `git clone https://github.com/dianxingaoshou/low-light-retinex-studio.git`。Windows 源码版按 README 安装 Python 3.12 后双击根目录的「启动系统.bat」，首次联网安装依赖。课程提交包已随附便携运行环境、英文识读组件和训练图，可解压后离线运行。 [Windows 快速上手](../../README.md#快速上手) · [课程报告和车库案例](../../低照度图像增强与离线文字识读_课程项目报告.md#88-实拍应用案例)
