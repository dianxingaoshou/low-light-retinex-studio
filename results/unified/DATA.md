# 一体化自适应 Retinex 的独立实拍测试数据

这一批实拍照片检验同一采集来源上的新场景。SICE 来自包围曝光序列，参考图是作者从多个多曝光融合或 HDR 候选结果中选出的标签。LSRW 以同场景的正常曝光实拍照为参考，Huawei、Nikon 是之前出现过的设备系列。三组分别统计。[SICE 作者项目](https://github.com/csjcai/SICE) · [SICE 固定镜像](https://huggingface.co/datasets/okhater/SICE/tree/1a65a70ad5ae9feef5f8402dfa42347652ce1f2c) · [LSRW 作者项目](https://github.com/JianghaiSCU/R2RNet) · [LSRW 固定镜像](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405)

## 取样和核验

选图前固定如下规则。只使用数据集目录、文件名、参考图近重复信息，选图过程没有调用增强算法。

1. 将 SICE 整理版 test 的 47 个场景按数字场景号排序，取从零开始的第 1、3、…、45 个场景。上批次使用了偶数索引。这 23 个候选场景依次交替使用各自 `low*.jpg` 中最小和最大编号，对应参考为本场景的 `label.jpg`。如与历史参考或已选参考近重复，按预定规则记录并剔除。
2. LSRW 的 Huawei 和 Nikon 分别使用发布目录中的 2,450 及 3,150 对真实照片。每台设备按数字文件名排序，等分成 12 个序号区间。取距区间四分之一位置最近的候选，等距时先取较小序号；近重复时按距该位置的距离依次替换。上批次取各区间的中点。
3. 对比 598 张历史参考图，包括 LOL 训练/验证集 485 张、先前诊断图 15 张、LSRW Eval 的 50 张，以及上批次独立测试的全部 48 张。使用 63 位感知哈希，汉明距离 ≤8 判为近重复。同样检查本批次内部的参考图。
4. 获取原文件时核验固定提交上的 SHA-256。EXIF 转正后，检查正负曝光对的原始宽高是否相同，再用相同的 Pillow Lanczos 等比缩至最长边 800 像素，保存为 RGB PNG。记录低分辨率亮度梯度相关系数以辅助核对图像配对。

原图与处理后的 PNG 保存于 `%TEMP%\retinex-fusion-test`。[逐对来源与哈希](test.csv) · [核验记录](data-audit.json)

最终纳入 SICE 23 对、Huawei 12 对、Nikon 12 对，全部预选对入选。94 个原始文件和 94 张评测 PNG 均通过 SHA-256 校验。测试清单的 SHA-256 为 `eb0c827b4b6e1aa1b75fc38886a424f651a93f43f924961738c63ecc46cd8134`。本批与 598 张历史参考的最小感知哈希距离为 16/63，本批内部为 18/63。输入和参考的亮度梯度相关系数中位数为 0.9167，最低为 0.5222。

逐张核对整图平均编码亮度后，46 张输入低于参考。SICE-49 按固定规则选到的曝光均值为 0.9703，融合参考为 0.4135。清单完整保留这张过曝输入，因此总表覆盖 46 张偏暗输入和 1 张过曝输入。

## 复现

在项目根目录的 PowerShell 中运行。已下载并通过哈希核验的图像会从缓存复用。

```powershell
.\.venv\Scripts\python.exe .\prepare_exposure_data.py
.\.venv\Scripts\python.exe .\prepare_constrained_test.py --unified
```
