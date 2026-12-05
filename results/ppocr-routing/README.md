# Tesseract 首轮识读与轻量 PP-OCR 补救

本页记录初版 PP-OCR 60/60 路由，复现脚本保留该实验设置。桌面当前默认使用后续实拍验证通过的双识别器校准规则。[当前默认规则](../ppocr-calibrated/README.md) · [非空替换校验试验](../ppocr-guard/README.md)

整图自动增强仍默认关闭笔画保护，普通增强和导出均沿用 Retinex 与轻量 CNN。桌面「识读选区」先用 Tesseract 四视图读取用户框出的词或行；只有首轮为空或分数低于 70 才进入 PP-OCR 分支。英文以外的 Tesseract 配置和本机补救模型不可用时保留首轮结果。补救使用英文 PP-OCRv5 Mobile 的行识别模型，ONNX Runtime 只加载 CPU provider。候选在本机计算并显示在选区对话框，模型文件可以提前准备。[实现](../../text_recognition.py) · [PP-OCR 引擎](../../ppocr_recognition.py) · [固定模型](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b)

ConfRoute 研究根据首轮识读置信度选择是否调用补救模型，并对比错误率与调用成本。本项目借鉴这个路由思路，将补救模型换成离线英文 PP-OCRv5 Mobile，比较每张照片的首轮与最终转录。ConfRoute 的数据和阈值来自其自身实验，本项目在开发集重新选择策略。[Kim 等，IJDAR 2026](https://doi.org/10.1007/s10032-026-00620-7) · [PP-OCRv5，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Cui_PP-OCRv5_A_Specialized_5M-Parameter_Model_Rivaling_Billion-Parameter_Vision-Language_Models_on_CVPR_2026_paper.pdf#page=1)

新留出集的 CER 从 **40.57% 降至 16.95%**，平均选区耗时增加 **6.12 ms（1.95%）**。38 张照片改善、4 张退步，其中 2 张从整词正确变为错一字。

## 开发集与留出集

- **开发集。** 使用前一轮的 96 张 TextOCR 实拍照片，复用原图与增强图的相同裁切位置。在首轮符合触发条件的照片上记录 PP-OCR 的原图、增强图和双图一致候选。分开考察填补空读法和替换非空低置信读法的门槛。各候选至少有两个可计分字符；双图方案要求实际图像不同、读法一致。优先选择开发集中没有把完全正确结果改错的策略，再按编辑数、退步张数、补救调用次数和门槛保守程度选定规则。[开发集清单与来源](../text-rescue/holdout/README.md)
- **新留出集。** 重新冻结 96 张从未参与本项目调参的 TextOCR 实拍图，排除了前四轮的全部 960 张候选照片并进行精确和近重复筛查。输入是实拍图中的低亮度文字，拍摄时段和现场照度未知。开发结束并固定模型、参数和规则后才运行新留出。[冻结数据和去重核验](holdout/README.md)
- **统一评测。** 整图长边上限为 800 像素，先执行相同的自动增强，再投影并裁切冻结的文字框。基线为固定的 Tesseract 英文权重、OEM 1、PSM 7，路由沿用完全相同的首轮。CER 按字符插入、删除和替换次数除以参考字符数计算。时延包含选区处理与识读，整图增强另计。预热后轮换先后顺序运行，按源照片做配对重采样。

## 开发集选择与冻结规则

| 各输入方式的开发集最佳规则 | 空结果门槛 | 弱非空门槛 | CER ↓ | 字符编辑数 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Tesseract 首轮 | — | — | 42.16% | 250 |
| PP-OCR 原图选区 | 60 | 60 | 9.78% | 58 |
| PP-OCR 增强图选区 | 70 | 60 | 11.97% | 71 |
| PP-OCR 原图和增强图需一致 | 60 | 60 | 16.53% | 98 |

原图规则处理了 64 张低置信或空结果，采纳 56 张，51 张的编辑数减少，开发集没有样本退步。9 张首轮为空的照片中有 8 张得到补救读法。把任一门槛从 60 降到 50 未增加收益，按并列优先较严格的规则选 60/60。Tesseract 的首轮门槛仍是 70；两个分数来自不同识别器，分别用于触发和采纳。[开发集逐图记录](dev/development_per_photo.csv) · [完整规则网格](dev/policy_grid.csv) · [开发环境](dev/run.json)

在提交 `0f4e5bd` 冻结生产规则。对触发的英文选区，直接把**原图选区**交给 PP-OCR 做一次行识别。候选包含至少两个可计分字符、PP-OCR 至少给 60 分且读法有实际变化时，采纳为最终候选；否则保留首轮。采纳后的结果仍显示「待核对」，对话框可同时查看首轮和补救读法及来源。新留出的结果只用于评价。

## 新实拍留出结果

| 指标（96 张，525 个参考字符） | Tesseract 首轮 | PP-OCR 路由 |
| --- | ---: | ---: |
| CER ↓ | 40.57% | 16.95% |
| 字符编辑数 ↓ | 213 | 89 |
| 整词正确 ↑ | 43 | 61 |
| 空读法 ↓ | 9 | 2 |
| 平均选区耗时（ms）↓ | 313.81 | 319.93 |
| 选区耗时 P95（ms）↓ | 344.42 | 348.62 |

- **识读。** CER 配对差为 −23.62 个百分点，95% 重采样区间为 [−31.02, −16.55]。59 张触发 PP-OCR，50 张采纳新读法。37 张首轮达到门槛的样本逐字保留原结果，并且没有调用 PP-OCR。触发子集 CER 从 63.86% 降至 25.23%。7 张从空结果变为可读，其中 4 张整词正确。[OCR 汇总](ocr_summary.csv) · [配对统计](ocr_paired.csv)
- **退步样本。** 38 张减少编辑错误，4 张增加，54 张持平。退步样本均多一个字符编辑，其中两张首轮整词正确，替换后有误；PP-OCR 在这两张上仍给出 89.44 和 98.44 分。实际采纳后保留「待核对」提示。开发集的零退步只描述当时的规则筛选结果。[逐图 OCR](ocr_per_photo.csv) · [路由和逐图耗时](runtime_per_photo.csv)
- **CPU 耗时。** 热启动下平均选区总耗时增加 6.12 ms（+1.95%），95% 配对区间为 [+4.81, +7.38] ms。触发样本平均增加 10.02 ms；未触发样本为 321.75 → 321.66 ms。整图增强平均 438.24 ms，单独计时。每个进程的 PP-OCR 会话首次加载单独发生；此表使用已经预热的 CPU 会话。[耗时汇总](runtime_summary.csv) · [配对时延](runtime_paired.csv) · [运行配置和版本哈希](run.json)

## 环境与复现

在 Windows 项目根目录运行。安装 Tesseract 及固定英文模型后，以下两步用于准备 PP-OCR 的依赖和权重，平时识读可以离线运行。Windows 桌面启动时先加载可选的 ONNX Runtime 库再启动 Qt；首次符合触发条件的选区才加载权重并创建推理会话。补救模型不可用时会保留首轮并在对话框显示状态。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r .\requirements-ppocr.txt
& $python .\prepare_ppocr.py
```

```powershell
$replay = '.\results\ppocr-routing-replay'
& $python .\prepare_ppocr_holdout.py --output "$replay\holdout\manifest.csv"
& $python .\benchmark_ppocr_routing.py --phase development --manifest .\results\text-rescue\holdout\manifest.csv --output "$replay\dev" --max-edge 800
& $python .\benchmark_ppocr_routing.py --phase holdout --manifest "$replay\holdout\manifest.csv" --output $replay --max-edge 800
```

[固定 Tesseract 版本与英文权重](../mill-ocr/README.md#复现) · [数据准备](../../prepare_ppocr_holdout.py) · [开发和评测脚本](../../benchmark_ppocr_routing.py)
