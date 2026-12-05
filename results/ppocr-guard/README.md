# PP-OCR 非空替换校验

桌面「识读选区」先用固定的 Tesseract 四视图识读。首轮为空时，继续用英文 PP-OCRv5 Mobile 读取原图选区，候选至少有两个字母或数字且分数达到 60 才采纳。首轮有文字时，两台引擎的分数分别过门槛，随后检查读法相差多少。保留首轮时可以在对话框查看已生成的候选，采纳 PP-OCR 时仍显示「待核对」。整图自动增强默认关闭笔画保护，两台识别器均在 CPU 上离线运行。[采纳规则源码](../../text_recognition.py) · [英文补救模型与安装方式](../ppocr-routing/README.md#环境与复现)

上轮实拍测试有两次把完全正确的首轮读法改成错一字符，PP-OCR 分别给出 89.44 和 98.44 分。这里给两台识别器设置独立门槛。字符差异用 NFKC 归一化、折叠大小写和保留字母数字后的 Levenshtein 编辑数表示，编辑比例以较长读法的字符数为分母。只涉及大小写、空白或标点的差异沿用首轮写法。场景文字识别研究发现词级置信度可能偏高，先前的置信度路由工作也单独评估了是否调用补救模型与最终识读效果。[初版误替换记录](../ppocr-routing/README.md#新实拍留出结果) · [场景文字识别置信度校准](https://link.springer.com/chapter/10.1007/978-3-031-25069-9_18) · [ConfRoute](https://doi.org/10.1007/s10032-026-00620-7)

## 开发集与新实拍留出集

- **开发集。** 使用前两轮共 192 张实拍图，每张一个冻结的文字框。旧版曾据其中一组选择 60/60 门槛。在另一组出现的误替换作为本轮开发信号。开发时记录两台识别器的分数、字符差异和相对官方转录的错误数，用同一批候选筛选规则。[第一组开发图清单](../text-rescue/holdout/README.md) · [第二组开发图清单](../ppocr-routing/holdout/README.md)
- **新留出集。** 固定规则后，再对新的 96 张 TextOCR 实拍图做一次评估。按照片排除前五轮的 1,200 张候选，用解码像素与感知哈希筛查重复。每张图从符合资格的文字框中选最暗的一处，按原图亮度冻结样本，筛图时未运行增强或识读。文字真值来自官方人工转录。[选样协议与数据来源](holdout/README.md) · [冻结清单](holdout/manifest.csv)
- **配对评测。** 图像长边上限为 800 像素，先执行同一版整图自动增强，再在相同选区运行旧规则与新规则。固定英文引擎、模型权重和 PP-OCR 原图输入。CER 用累计字符编辑数除以累计参考字符数。误替换指采纳候选后字符错误比 Tesseract 首轮更多，另列其中首轮完全正确的次数。两项算法对同一照片交替先后，在预热的 CPU 上重复计时，耗时覆盖选区预处理与识读。

## 开发集选出的规则

开发集比较了 698 种策略，含旧版 60/60 与仅补空。先按「原本完全正确却被改错」的次数排序，再比较总字符编辑数、误替换次数和 PP-OCR 调用次数。仍持平时优先较严格的门槛。最优规则允许对首轮为空照常补救。已有读法时，Tesseract 需要不高于 60 分，PP-OCR 需要至少 60 分，归一化编辑距离需至少为 2。开发集选中的编辑比例上限是 100%，实际筛选的是差异字符数。分数分别使用各自模型的输出。[开发排序与冻结参数](dev/selection.json) · [规则网格](dev/policy_grid.csv)

| 开发集策略（192 张，1,118 个参考字符） | CER ↓ | 误替换 ↓ | 把原本完全正确改错 ↓ | 填补空结果 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 旧版 60/60 | 13.15% | 4 | 2 | 15 |
| 仅补空 | 34.97% | 0 | 0 | 15 |
| 新版非空校验 | 14.13% | 2 | 0 | 15 |

开发集首轮 Tesseract 的 CER 为 41.41%。新版与旧版在 18 张首轮为空的照片上输出完全相同，其中 15 张填入读法，10 张字母和数字全部正确。新版调用 PP-OCR 109 次，旧版 123 次。[开发集汇总](dev/development_summary.csv) · [逐图分数与字符差异](dev/development_per_photo.csv)

## 复现

在 Windows 项目根目录运行。先准备实验指定的 Tesseract 5.4.0.20240606 与固定英文权重，把 Tesseract 放到项目约定的缓存位置。使用其他路径时，给两条评测命令传入 `--tesseract` 和 `--tessdata`。开发脚本读取两份已提交的开发清单，留出脚本核对生产默认规则与开发集选择一致。模型和数据齐备后可离线评测。[固定的 Tesseract 可执行文件与英文权重](../mill-ocr/README.md#复现)

```powershell
$python = '.\.venv\Scripts\python.exe'
$replay = '.\results\ppocr-guard-replay'
& $python -m pip install -r .\requirements-ppocr.txt
& $python .\prepare_ppocr.py
& $python .\prepare_ppocr_guard_holdout.py --output "$replay\holdout\manifest.csv"
& $python .\benchmark_ppocr_guard.py --phase development --output "$replay\dev"
& $python .\benchmark_ppocr_guard.py --phase holdout --manifest "$replay\holdout\manifest.csv" --selection "$replay\dev\selection.json" --output $replay
```

[数据准备源码](../../prepare_ppocr_guard_holdout.py) · [开发与留出评测源码](../../benchmark_ppocr_guard.py)
