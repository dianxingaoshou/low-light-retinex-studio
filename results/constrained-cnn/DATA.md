# 曝光约束 CNN 的独立测试图像

[测试清单](test.csv)逐行给出来源文件、原始 SHA-256、评测用 PNG 的 SHA-256 及尺寸。原始图和缩放后的 PNG 保存在 `%TEMP%\retinex-constrained-test`。[数据核验](data-audit.json)

| 组 | 数量 | 输入与参考 | 和开发数据的关系 |
| --- | ---: | --- | --- |
| SICE | 24 | 相机拍摄的包围曝光序列中一帧，配同一场景的作者标签 | 另一项独立采集；镜像取自原 SICE Part 1。文件不含可靠的逐张相机型号 |
| Huawei | 12 | LSRW 同名实拍低照/正常曝光对 | 旧实验用过该设备的 Eval 图像，本轮取此前未使用的 Training data 文件 |
| Nikon | 12 | LSRW 同名实拍低照/正常曝光对 | 同上 |

SICE 的标签是原作者从 13 种多曝光融合和 HDR 算法的候选结果中，通过主观评价为每个场景挑出的参考图。LSRW 提供相机拍摄的正常曝光参考，两种参考口径分别报告。[SICE 作者项目](https://github.com/csjcai/SICE) · [SICE 镜像说明](https://huggingface.co/datasets/okhater/SICE/blob/1a65a70ad5ae9feef5f8402dfa42347652ce1f2c/README.md) · [LSRW 作者项目](https://github.com/JianghaiSCU/R2RNet) · [LSRW 镜像](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405)

### 预先固定的取样口径

1. SICE 镜像的 test 目录含 47 个场景。按数字场景号排序，取从零开始的第 0、2、4、…、46 个。所选场景依次交替使用 `low*.jpg` 中最小、最大的数字编号，每个场景使用自己的 `label.jpg`。具体输入编号见 CSV；曝光档数以镜像给出的文件为准。
2. LSRW 的 Huawei 2,450 对和 Nikon 3,150 对分别按数值文件名排序，各切为 12 个等宽序号区间。每区间先取中间位置，遇到近重复则按离中点的距离依次向外，平局先取较小序号。近重复使用参考图 63 位感知哈希的汉明距离 ≤8 判定，与 485 张 LOL 训练/验证参考图、15 张以往 LOL 诊断参考图、50 张以往 LSRW Eval 参考图以及已选测试图作比较。
3. 镜像固定到提交，下载时核对原图 SHA-256。每对按同样的 EXIF 方向转正并检查原始空间尺寸，两侧均用 Pillow Lanczos 等比缩小至长边最多 800 像素，以 RGB PNG 保存。每对记录低分辨率对数亮度梯度的相关系数，作为配对核验线索；此数值不参与选图或剔除。全程不使用增强结果筛选图片。

两次准备运行得到同样的核验记录，最终清单 SHA-256 为 `7fc8de25387a07b1dbbfeaa80e8fc25e8414866d25b552e8cb6349d27cfa07ce`。96 个原始文件和 96 个评测 PNG 已逐项复核哈希。测试参考与 550 个历史参考的最小感知哈希距离为 16/63，测试内部最小距离为 18/63；所有预选文件入选。LSRW 两个发布子目录各有一个名为 `Nikon/3019.jpg` 的文件，新旧参考图的字节和视觉内容均有差异，图像身份以数据集子目录、路径与哈希确定。

48 对图的梯度相关系数中位数为 0.9073。人工复核得分最低的五对，均为同一场景；其中 SICE-60 的实拍暗曝光主要保留窗户轮廓。缩放图只用于本次统一处理尺寸下的比较。

### 重建数据

在项目根目录执行。第一条命令准备此前开发数据及查重需要的参考图。

```powershell
.\.venv\Scripts\python.exe .\prepare_exposure_data.py
.\.venv\Scripts\python.exe .\prepare_constrained_test.py
```
