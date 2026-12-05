# 笔画保护的扩展文字识读测试

固定上轮的自动增强参数、Tesseract 英文权重与四视图选择逻辑。关闭与开启笔画保护的两组共用同一输入和同一字符计分规则。同步记录仅从原图识读的结果作为参考。

## LSTR 模拟低照压力测试

使用 Fu 等在 ICPR 2026 发表的 LSTR 官方测试部分。作者对来自 ICDAR2015、IIIT5K 和 WordArt 的文字图施加暗化、噪声、渐晕与模糊。本次对官方 6,588 个测试 ID 计算 `SHA-256("retinex-lstr-v1:" + ID)` 后排序，取前 128 张像素内容不同、边长至少 6、转录含可计分字符的词图。样本排序和筛选未使用任何 OCR 预测。评测沿用原尺寸，增强后再使用项目既有缩放和填边生成识读视图。词图长边中位数为 107.5 像素，范围 18–3159 像素。[作者论文](https://doi.org/10.1007/978-3-032-31452-9_9) · [数据卡固定版本](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/blob/619e3c1d3bb27135da785b77d3c414a946e37000/README.md) · [冻结清单](manifest.csv)

| 输入或流程 | 字符错误率 | 编辑数 / 591 字符 | 整词正确 / 128 |
| --- | ---: | ---: | ---: |
| 原图单视图 | 80.20% | 474 | 15 |
| 关闭笔画保护，增强图单视图 | 72.42% | 428 | 28 |
| 开启笔画保护，增强图单视图 | 73.94% | 437 | 27 |
| 关闭笔画保护，四视图选读 | 66.50% | 393 | 32 |
| 开启笔画保护，四视图选读 | 67.34% | 398 | 31 |

增强图单视图在 1 张上减少编辑、4 张上增加编辑，123 张的编辑数相同。四视图在 3 张上增加编辑，其余 125 张相同。按词图有放回配对重采样 5,000 次得到的 CER 差值 95% 百分位区间，分别为 +0.00 到 +3.77 个百分点和 +0.00 到 +2.17 个百分点。四视图在模拟低照条件下优于单图识读；这批样本的笔画保护对照出现退步。[运行汇总](ocr_summary.csv) · [配对变化](ocr_paired.csv) · [逐词记录](ocr_per_crop.csv)

单图 CPU 增强耗时平均 85.16 → 93.71 ms；增强加四视图识读平均 726.68 → 735.80 ms。增强阶段预热，每张轮换顺序以两次测量的中位数记入；OCR 计时包含本机识读进程。LSTR 只说明对该作者模拟退化的表现，和实拍测试分别解读。[耗时明细](runtime_per_crop.csv) · [环境及输入哈希](run.json)

### 复现

按项目原报告安装固定 Tesseract 权重后，在项目根目录执行。LSTR 下载约 365 MB。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-lstr'
$source = 'https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/resolve/619e3c1d3bb27135da785b77d3c414a946e37000'
New-Item -ItemType Directory -Force -Path $data | Out-Null
curl.exe --fail --location "$source/test.jsonl?download=true" -o (Join-Path $data 'test.jsonl')
curl.exe --fail --location "$source/low_light_test.zip?download=true" -o (Join-Path $data 'low_light_test.zip')
& $python .\benchmark_extended_text.py --dataset lstr --root $data --output .\results\stroke-replay-lstr
```

[固定 OCR 安装配置](../../mill-ocr/README.md#复现) · [测试脚本](../../../benchmark_extended_text.py)

## TextOCR 实拍暗部文字

使用 Singh 等在 CVPR 2021 发布的 TextOCR v0.1 官方验证标注和 Open Images 真实照片，从 3,124 张验证照片中按 `SHA-256("retinex-textocr-val-v1:" + 图像 ID)` 排序固定前 240 张。240 张均下载成功，其中 208 张的读图尺寸与官方标注匹配且具有合格的近水平文字框。合格框宽至少 20 像素、高至少 12 像素，归一化转录包含 3–24 个 ASCII 字母或数字。每张图只保留原输入框内亮度中位数最低的词，再选出 64 张不同照片对应的最暗词框。没有采用 OCR 预测、增强后亮度或改进结果筛样。[TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) · [官方验证集及 CC BY 4.0 标注说明](https://textvqa.org/textocr/dataset/) · [筛选记录](textocr/selection.json) · [冻结清单](textocr/manifest.csv)

选区亮度中位数的范围为 0.002–0.176，中间值为 0.101。整张照片的相同指标在 0.028–0.992 之间，因此本组测试涵盖真实图像里的低亮度文字区域，包括较亮构图中的暗区。采集时段与实测照度未在这些标注中给出。图像来自 Open Images 的 `train/` 公开存储路径，评测身份由 TextOCR 官方验证清单确定。两种方案对完整照片执行增强，再按同一冻结坐标裁词、调用相同的本地 OCR。每个词框在四周加 2 像素上下文，遇图像边界时截断。

| 输入或流程 | 字符错误率 | 编辑数 / 364 字符 | 整词正确 / 64 |
| --- | ---: | ---: | ---: |
| 原图单视图 | 50.82% | 185 | 18 |
| 关闭笔画保护，增强图单视图 | 53.85% | 196 | 17 |
| 开启笔画保护，增强图单视图 | 55.22% | 201 | 16 |
| 关闭笔画保护，四视图选读 | 43.96% | 160 | 24 |
| 开启笔画保护，四视图选读 | 45.60% | 166 | 22 |

笔画保护开启后，增强图单视图在 2 张上减少编辑、3 张上增加编辑，59 张编辑数持平。四视图的相应计数为 2、5 和 57。以照片为单位重采样 5,000 次，开启减去关闭的 CER 差值 95% 百分位区间分别为 −0.78 到 +4.23 个百分点和 −0.29 到 +4.14 个百分点。这批数据上的点估计退步，两段区间均包含 0。[逐区计分](textocr/ocr_per_crop.csv) · [配对变化](textocr/ocr_paired.csv) · [识读汇总](textocr/ocr_summary.csv)

全图 CPU 平均增强耗时 812.79 → 842.21 ms（约 +3.6%），增强加四视图识读平均 1170.74 → 1199.98 ms。[耗时明细](textocr/runtime_per_crop.csv) · [环境与输入校验值](textocr/run.json)

### TextOCR 复现

```powershell
$python = '.\.venv\Scripts\python.exe'
$replay = '.\results\stroke-replay-textocr'
& $python .\prepare_extended_textocr.py --output "$replay\manifest.csv"
& $python .\benchmark_extended_text.py --dataset textocr --manifest "$replay\manifest.csv" --output $replay
```

直接用仓库的 `textocr/manifest.csv` 将 `--manifest` 指向其实际路径，可以复跑固定子集，只下载缺少的对应源图，并逐张复核 SHA-256。

[样本准备脚本](../../../prepare_extended_textocr.py)
