# 固定 OCR 的文字识别对比

## 标注与评价

从 MILL-s 官方测试的最亮参考图手工标注可辨认且完整的拉丁字母标签，对同一设备与场景的全部照度使用相同矩形。选区和转录在查看增强结果或 OCR 分数前写入清单。MILL 的 10 个选区覆盖 3 个物理布置，每个布置由两台设备拍摄。重复拍摄和同一标签的多个曝光属于同一布置。DSLR 的 Test13 缺少第 9 档，因此每种算法在 99 个选区与照度组合上测试。对最亮参照另外识别一次，观察引擎在这些小字上的基准表现。[MILL 标注](annotations.csv) · [逐行识别结果](per_line.csv) · [设备和照度分组汇总](summary.csv)

所有方案裁切同一坐标，转灰度，双三次插值放大 3 倍。Tesseract 使用英文模型、LSTM 引擎（OEM 1）和单行模式（PSM 7），同一配置用于原图、参考和增强结果。将转录与预测按 Unicode NFKD 处理，统一大小写，保留拉丁字母 a–z 与数字 0–9。字符错误率（CER）是所有字符编辑次数除以参考字符总数，编辑包括插入、删除和替换。整行正确要求归一化后的文字完全一致，OCR 空输出正常计入删除错误。[Tesseract 官方配置](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html) · [版本、模型与校验值](run.json)

## MILL-s 结果

| 方法 | CER ↓ | 整行正确 |
| --- | ---: | ---: |
| 原始低照图 | 89.47% | 1/99 |
| 区域 CNN | 87.08% | 5/99 |
| 亮度色度分离版 | 87.92% | 5/99 |
| Multinex-Nano | 93.82% | 0/99 |
| 单张曝光策略（探索） | 88.48% | 2/99 |
| 一致性曝光策略（探索） | 90.31% | 2/99 |
| 最亮实拍参照 | 86.11% | 1/10 |

最亮实拍参照也只有 1/10 行识别完整。曲面包装、装饰字体、微小字号和 600 × 400 的分辨率都增加了固定识别器处理的难度。区域 CNN 本组 CER 比原始低照图低 2.39 个百分点，亮度色度分离版低 1.54 个百分点。在相对明亮的 8–10 档，两版的 CER 均高于原图。本组的总体识别率很低，照度重复也扩大了同一标签的影响。

![MILL-s DSLR Test13 同一包装文字的三个照度局部对照](example.png)

图取冻结标注的第一条，展示 DSLR Test13 的 1、5、10 档。同一选区统一放大，原始数据由 Maria Pilligua、David Serrano-Lozano、Pai Peng、Ramon Baldrich、Michael S. Brown 和 Javier Vazquez-Corral 发布，数据卡标为 MIT。此图进行了裁切、尺寸变换与增强处理。[数据许可](https://huggingface.co/datasets/davidserra9/MILL) · [论文](https://arxiv.org/abs/2511.15496)

## Cambridge 实拍补充

考虑到 MILL-s 上最亮参照的低识别率，在 Cambridge 静态曝光序列的 4 个历史场景上另做了一组诊断。先在较长曝光的参考图上手工标注 14 行，再用相同引擎评测短曝光原图和三种算法。这里每个场景只有一对曝光，代码中用索引 1 表示输入。该索引与 MILL 的第 1 档无关。[补充图像清单](cambridge_pairs.csv) · [独立标注](cambridge_annotations.csv) · [逐行结果](cambridge/per_line.csv) · [汇总](cambridge/summary.csv)

| 方法 | CER ↓ | 整行正确 |
| --- | ---: | ---: |
| 原始短曝光图 | 49.56% | 3/14 |
| 区域 CNN | 66.37% | 2/14 |
| 亮度色度分离版 | 66.37% | 2/14 |
| Multinex-Nano | 42.48% | 3/14 |
| 较长曝光参照 | 46.90% | 3/14 |

此组中，两个项目模式相对原始短曝光图的 OCR 字符错误率均上升。MILL-s 的曝光策略只在 MILL-s 上评测。两个小样本分别报告，固定 OCR 的结果会随字体、几何和场景变化。

![Cambridge-01 封面上 THE 的同位置局部对照](cambridge/example.png)

图源为 Kanita Karaduzovic-Hadziabdic、Jasminka Hasic Telalovic 和 Rafal K. Mantiuk 的实拍序列。© 2016 Kanita Karaduzovic-Hadziabdic，本图进行了裁切、尺寸变换与增强，沿用 CC BY 4.0。[实拍源数据](https://doi.org/10.17863/CAM.6881) · [图片许可](https://creativecommons.org/licenses/by/4.0/) · [此组运行校验值](cambridge/run.json)

## 复现

本次在 Windows 使用 UB Mannheim 的 Tesseract v5.4.0.20240606。解包或安装后，将下方 `$exe` 指向实际 EXE，三个方法的图像生成步骤见主评测。[Tesseract 历史包目录](https://digi.bib.uni-mannheim.de/tesseract/) · [本次安装包](https://digi.bib.uni-mannheim.de/tesseract/tesseract-ocr-w64-setup-5.4.0.20240606.exe) · [主评测](../mill/README.md)

```powershell
$python = '.\.venv\Scripts\python.exe'
$ocr = Join-Path $env:TEMP 'retinex-mill-ocr'
$exe = Join-Path $ocr 'tesseract\tesseract.exe'
$tessdata = Join-Path $ocr 'tessdata-fast-fixed'
New-Item -ItemType Directory -Force -Path $tessdata | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/923915d4ced2a7235221788285785a29c4a42d4a/eng.traineddata' -OutFile (Join-Path $tessdata 'eng.traineddata')
& $python .\benchmark_mill_ocr.py --tesseract $exe --tessdata $tessdata --output .\results\mill-ocr-replay --figure
```

若已生成两种 MILL 曝光策略，再加 `--extra-method mill_policy_single --extra-method mill_policy_consistent` 可一并评估。

Cambridge 复现沿用 `prepare_region_test.py` 下载和校验原图，需要主报告中的 Multinex 隔离环境。`$nanoPython` 指向该环境的 Python。生成两种本地结果和 Nano 结果后，再用本组清单启动相同 OCR。

```powershell
$cambridge = Join-Path $env:TEMP 'retinex-region-test'
$boxes = '.\results\mill-ocr\cambridge_annotations.csv'
$pairs = '.\results\mill-ocr\cambridge_pairs.csv'
$predictions = Join-Path $ocr 'cambridge-predictions'
& $python .\prepare_region_test.py --root $cambridge
& $python .\benchmark_mill.py predict --data-root $cambridge --manifest $pairs --predictions $predictions
& $nanoPython .\run_multinex_mill.py --data-root $cambridge --manifest $pairs --output (Join-Path $predictions 'multinex_nano')
& $python .\benchmark_mill_ocr.py --data-root $cambridge --manifest $pairs --annotations $boxes --predictions $predictions --tesseract $exe --tessdata $tessdata --output .\results\mill-ocr-replay\cambridge --figure
```
