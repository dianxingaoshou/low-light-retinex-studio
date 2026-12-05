# 单字符分歧的 PP-OCR 采纳规则

桌面「识读选区」先用 Tesseract 识读原图、增强图和两张局部处理图。现行规则在结果为空或不到 70 分时调用英文 PP-OCRv5 Mobile，候选有至少两个字母或数字且达到 60 分才可能替换。上一轮对单字符差异一律保留首轮结果，使留出集的 7 张有益修正被挡回。这里改为只在两台识别器相差一次字符编辑时，联合检查多视图支持和对应位置的 PP-OCR 分数。两条规则共用空结果补救、CPU 离线模型和整图默认关闭的笔画保护。[现行规则与安装方式](../ppocr-routing/README.md) · [上一轮结果](../ppocr-guard/README.md#新实拍留出结果)

## 怎么处理单字符分歧

1. 将首轮与候选分别做 NFKC 归一化，折叠大小写，只保留字母数字。当两条读法相差一次替换、插入或删除时开始校验。
2. 在 Tesseract 的处理结果中，分别数有多少视图读成首轮和候选。预处理后像素相同的视图只计一次。两者票数相减，得到首轮对候选的支持优势。
3. PP-OCR 单次推理同时提供行级分数和字符级分数。取贪心 CTC 解码中每个字符对应连续帧的最高分。替换或插入直接读取分歧字符的分数。重复字符存在多个可能对齐位置时，取其中最低分。PP-OCR 省掉的字符没有输出分数，取相邻已输出字符的最低分作为间接证据，开发时也比较是否额外要求另一个 Tesseract 视图给出相同省略。
4. 空结果继续按原门槛补救。其他编辑距离沿用现行规则。候选通过采纳门槛后，桌面对话框仍提供核对提示和两台引擎的读法。

这里的字符分数和视图票数是用于设门槛的信号。同一台引擎的多种预处理仍会产生相似错误，CTC 单帧峰值也可能对错字给出高分。[代码](../../text_recognition.py) · [PP-OCR 解码代码](../../ppocr_recognition.py) · [CTC 原论文](https://www.cs.toronto.edu/~graves/icml_2006.pdf) · [场景文字置信度校准研究](https://link.springer.com/chapter/10.1007/978-3-031-25069-9_18)

## 开发和留出协议

- **开发集**使用前三轮的 288 张实拍图，每张取一个已固定的文字框。开发只对分歧字符分数、首轮支持优势和删除补充条件做网格搜索。优先减少原本完全正确却被改错的次数，再比较累计编辑数和误替换次数。[第一批](../text-rescue/holdout/README.md) · [第二批](../ppocr-routing/holdout/README.md) · [第三批](../ppocr-guard/holdout/README.md)
- **新留出集**包含 96 张未参与本项目规则开发的 TextOCR 实拍图。选样从前六轮的 1,440 张候选之外开始，做解码 RGB 和感知哈希筛查，使用官方转录计分。利用原图文字区亮度筛选，采样过程未调用 OCR。[冻结清单与筛选细节](holdout/README.md)
- **配对指标**在同一张自动增强图和同一选区上运行两条规则，图像长边上限 800 像素。CER 按累计编辑数除以参考字母数字总数计算。采纳 PP-OCR 后比首轮多出字符错误，记为一次误替换，并单列原本完全正确的案例。CPU 热态计时包含选区预处理和识读，排除整图增强及模型冷启动，按图轮换运行顺序。
- **默认规则启用条件**在查看留出结果前确定。CER 和误替换次数至少一项改善，且两项及原本完全正确却被改错的次数均不增加。空结果补救须一致，平均 CPU 选区耗时最多增加 5%。

开发网格保留现行规则作基准。还纳入票数优势上限为 4 的对照组，该上限在四个视图下不会约束票数。正式比较使用票数优势上限低于 4 的方案。

## 开发集选出的规则

在 61 种组合中，选中分歧字符至少 **99 分**且首轮支持优势至多 **3 票**的组合。删除使用相邻字符分数和同样的票差门槛。触发调用、原有行级门槛和空结果补救均沿用现行规则。[冻结参数和排序标准](dev/selection.json) · [完整开发网格](dev/policy_grid.csv)

| 指标（288 张，1,613 个参考字符） | 现行规则 | 分歧字符校验 |
| --- | ---: | ---: |
| CER ↓ | 13.89% | 13.95% |
| 误替换 ↓ | 4 | 2 |
| 把原本完全正确改错 ↓ | 2 | 0 |
| 填补空结果 ↑ | 24/28 | 24/28 |

现行规则采纳的 17 个单字符分歧中，分歧字符校验保留了 11 个。上轮挡回的 7 张有益修正中，有 5 张在本轮开发中恢复采纳。该组实拍图仅用于本轮开发。[开发数据汇总](dev/development_summary.csv) · [逐图分数、票数与错误计数](dev/development_per_photo.csv)

## 复现

在 Windows 项目根目录执行。先准备固定版本的 Tesseract 及英文权重，把可执行文件和权重放到实验约定的位置。使用自定义路径时，在两条评测命令上指定 `--tesseract` 与 `--tessdata`。模型和数据就绪后，识读与评测均可离线运行。[Tesseract 及固定权重](../mill-ocr/README.md#复现)

```powershell
$python = '.\.venv\Scripts\python.exe'
$replay = '.\results\ppocr-character-replay'
& $python -m pip install -r .\requirements-ppocr.txt
& $python .\prepare_ppocr.py
& $python .\prepare_ppocr_character_holdout.py --output "$replay\holdout\manifest.csv"
& $python .\benchmark_ppocr_character.py --phase development --output "$replay\dev"
& $python .\benchmark_ppocr_character.py --phase holdout --manifest "$replay\holdout\manifest.csv" --selection "$replay\dev\selection.json" --output $replay
```

[数据准备脚本](../../prepare_ppocr_character_holdout.py) · [配对评测脚本](../../benchmark_ppocr_character.py)
