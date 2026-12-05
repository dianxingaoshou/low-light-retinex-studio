# 自动增强中的文字笔画保护

这里记录提交 `43bd104` 的初版笔画保护。后续分别测试了整图门控和按需处理文字选区。当前整图自动增强默认关闭笔画保护，框选文字时使用本机 Tesseract 比对保护候选。[整图门控](../stroke-gated/README.md) · [当前选区实测](../stroke-roi/README.md)

## 论文依据与算法

Chengpei Xu 等的 *Seeing Text Clearly in the Dark: Unifying Localization and Enhancement via Deep Morphological Synergy* 在 2026 年 11 月在线发表于 *IEEE Transactions on Pattern Analysis and Machine Intelligence*。作者用成对的深层形态学操作联合学习低照文字定位和曝光增强，使提高可见度与保留文字拓扑连通性同时发生。本项目采用其中对笔画连续性的约束思路，用固定灰度形态学和原有噪声估计构建 CPU 模块。论文在 LATeD 评估文字定位，本项目评估图像质量和指定文字选区的识读。[IEEE 论文](https://doi.org/10.1109/TPAMI.2026.3753279) · [作者摘要](https://pubmed.ncbi.nlm.nih.gov/43019268/)

1. **找亮、暗细结构。** 对输入亮度分别做灰度开运算与闭运算。输入减去开运算保留窄亮结构，闭运算减去输入保留窄暗结构。横、竖及两个对角方向上至少三个连续像素同向响应，才给中心像素保护权重。宽而平的背景及孤立坏点缺少这类证据。
2. **用曝光与噪声约束权重。** 形态学响应要超过两个 8 位亮度级与两倍局部噪声标准差之和。局部增益和原有补光参与度进一步限制保护范围。补光参与度为零时，笔画模块的权重也是零。
3. **在渲染内保留笔画。** 先减弱高置信笔画位置的亮度平滑，最多减少原亮度去噪权重的 65%。合成亮度时，如果中心增益与邻域增益的差异压低了原有笔画对比度，就按原极性做有界补偿，最大约 4.4 个 8 位亮度级。沿用同一曝光增益图、区域 CNN 和后续白平衡。

保护图可能覆盖有相似形状的细纹理。连续性规则保留原图中有支撑的像素，不补画已经完全消失的笔画。权重图在桌面「去噪强度」页可查看，也随增强结果导出为 `stroke_protection.png`。[形态学实现](../../algorithms/stroke_protection.py) · [融合入口](../../algorithms/fusion.py) · [亮度渲染](../../algorithms/adaptive.py)

## 对照试验

逐张配对比较自动增强的笔画保护关闭与开启，曝光、区域 CNN 去噪、自动白平衡、OCR 模型等共用相同设置。关闭保护对应加入模块前的自动增强（`ba3c1a6`），开启对应该版本的笔画保护（`43bd104`）。保护的固定阈值和幅度在本轮运行前设定，未用实测转录调参。MILL 与 ESTR 都曾用于前序功能评估，本轮属于固定测试集回归。

- **MILL-s 整图。** 8 个实物场景，由 Nikon D5200 和 Samsung Galaxy S7 在不同照度拍摄。使用官方测试的 159 张 600 × 400 低照帧和对应最高照度参照，以 RGB PSNR、SSIM、CIE76 色差和处理时延为主。公开逐图差值、设备和照度分组以及按物理场景聚合的差值。同场景的设备和照度重复拍摄应作为相关观测。[固定测试范围](../mill/data/README.md) · [MILL 论文，CVPR Findings 2026](https://openaccess.thecvf.com/content/CVPR2026F/papers/Pilligua_Evaluating_Low-Light_Image_Enhancement_Across_Multiple_Intensity_Levels_CVPRF_2026_paper.pdf#page=1)
- **MILL-s 识读。** 两种方案先增强完整图，再裁切已冻结的 10 个文字框。不同设备和照度合计 99 个框与帧组合，来自 3 个物理场景。裁切后以相同的灰度转换和双三次插值放大 3 倍，再识读同一坐标。该组主要用于观察背景、光源和曝光一起变化时的识读差异。[固定标注](../mill-ocr/annotations.csv)
- **ESTR 识读。** 使用全部 60 张作者已裁切的真实夜间词图，在其原尺寸上执行自动增强。分别记录固定 OCR 对增强图的读法，以及桌面四视图策略选出的读法。该集没有配对正常曝光图，所以报告 OCR 和时延。[冻结数据说明](../text-recovery/data/README.md) · [ESTR 论文，ICPR 2026](https://link.springer.com/chapter/10.1007/978-3-032-31452-9_9)

两组识读均用 Tesseract 5.4.0.20240606、同一固定英文权重、OEM 1、PSM 7。字符错误率（CER）为字级编辑数除以参考字符总数，空结果照常计入删除。MILL 保留归一化后的拉丁字母与数字，ESTR 使用桌面 NFKC、大小写折叠和字母数字过滤，两组结果分别计算。增强计时在 AMD Ryzen 7 9700X 的单线程数值环境下预热。每张两次轮换先后顺序取中位数，读取、质量计算和 OCR 另计。[运行环境和校验值](run.json)

## 实测结果

### MILL-s 画质与速度

| 指标 | 保护关闭 | 保护开启 | 开启减去关闭 |
| --- | ---: | ---: | ---: |
| RGB PSNR（dB）↑ | 19.2873 | 19.2779 | −0.0094 |
| SSIM ↑ | 0.59124 | 0.59184 | +0.00061 |
| CIE76 色差 ↓ | 14.6603 | 14.6660 | +0.0057 |
| 过亮帧数 ↓ | 64/159 | 64/159 | 0 |
| 纯增强平均耗时（ms/张）↓ | 215.26 | 226.19 | +10.93（+5.1%） |
| 纯增强第 95 百分位耗时（ms/张）↓ | 232.84 | 251.28 | +18.44 |

全图 SSIM 略升，PSNR 和色差略退。8 个物理场景的平均 PSNR 均小幅下降，说明目前的收益集中在局部结构，未体现为一致的整图画质提升。Level 1–3 的 PSNR 和 SSIM 都略降，Level 8–10 则都略升。过亮采用输出平均亮度比参考高 0.05 以上的既有定义。[跨设备和照度汇总](mill_summary.csv) · [逐图结果](mill_per_image.csv) · [按物理场景配对差值](mill_paired_by_scene.csv) · [速度汇总](mill_runtime.csv)

### 字符错误率

| 数据与识读方式 | 保护关闭 CER | 保护开启 CER | 编辑数 | 整词或整行正确 |
| --- | ---: | ---: | ---: | ---: |
| MILL 固定文字框，单图识读 | 86.52% | 85.39% | 616 → 608 / 712 字符 | 3 → 3 / 99 |
| ESTR 增强图，单视图识读 | 20.79% | 20.79% | 79 → 79 / 380 字符 | 41 → 41 / 60 |
| ESTR 四视图选读 | 16.58% | 16.32% | 63 → 62 / 380 字符 | 42 → 43 / 60 |

- **MILL。** 99 个配对选区中，10 个编辑数下降，6 个上升，83 个持平。整行正确仍只有 3 个，说明这些小文字的实际识读难度很高。该结果来自 3 个物理场景，合并 CER 仅用于描述这批固定选区。[逐区结果](mill_ocr_per_crop.csv) · [按设备与照度汇总](mill_ocr_summary.csv)
- **ESTR。** 单视图一个变好、一个变差。四视图的总改善来自 `l028` 一张，将 “A. I.” 恢复为 “A. T.”。空结果仍为 3 张，待核对从 20 增至 22。原尺寸词图的平均增强时间从 8.58 增至 9.14 ms，增强加四视图识读的平均时间从 336.46 增至 337.28 ms。这是一个小幅、可定位到样本的改善，是否能迁移到其他现场照片仍需新的实拍样本验证。[逐词结果](estr_ocr_per_crop.csv) · [配对差值](estr_ocr_paired.csv) · [识读统计](estr_ocr_summary.csv) · [速度汇总](estr_runtime.csv)

### 实拍对比图

MILL 固定展示 DSLR Test13 的第 1、5、10 档，每一行共享同一输入、裁切位置和显示尺度。

![MILL 同场景三个照度下的输入、改进前、改进后及参照](mill-comparison.png)

![MILL 同一印刷标签在三个照度下的局部放大](mill-detail.png)

ESTR 固定展示清单前四张。附图单列增强图单视图识读中编辑数发生变化的全部两个样本，分别为改善与退步案例。

![ESTR 清单前四个夜间词图的输入及改进前后对照](estr-comparison.png)

![ESTR 单图识读的两个变化样本，同列展示改善和退步](estr-ocr-changes.png)

[图像来源、署名与许可](LICENSE-data.md)

## 复现

安装仓库依赖与固定 Tesseract 权重后，在 PowerShell 中执行。准备数据时需联网，数据就绪后评测在本机离线完成。

```powershell
$python = '.\.venv\Scripts\python.exe'
$ocr = Join-Path $env:TEMP 'retinex-mill-ocr'
& $python .\prepare_mill.py
& $python .\prepare_low_light_text.py
& $python .\benchmark_stroke_protection.py --tesseract "$ocr\tesseract\tesseract.exe" --tessdata "$ocr\tessdata-fast-fixed" --output .\results\stroke-replay
```

[固定 Tesseract 和模型获取](../mill-ocr/README.md#复现) · [评测脚本](../../benchmark_stroke_protection.py)
