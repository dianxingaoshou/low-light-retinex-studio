# 双识别器置信度校准与分歧分流

Tesseract 的行分数来自选中视图的词分数，PP-OCR 的行分数来自 CTC 解码。两台识别器的分数各有尺度。在上一轮新留出集上，99 分的单字符门槛挡掉了三次有益修正，同批唯一一次误替换出现在相差四个编辑的读法上。本轮把两侧行分数分别映射为「归一化读法完全正确」的概率估计，再为单字符和多字符分歧分别选择采纳规则。[上一轮测试](../ppocr-character/README.md#新实拍留出结果) · [当前改动源码](../../text_recognition.py)

## 置信度校准

- **数据。** 使用前四轮共 384 张实拍开发图及其固定的人工标注。校准取首轮有读法、触发 PP-OCR、PP-OCR 候选至少有两个字母或数字、且与首轮至少相差一个归一化字符编辑的子集。候选包含原规则因不到 60 分而舍弃的读法。两侧均用相同的标签标准，做 NFKC 归一化、折叠大小写、只保留字母数字后逐字匹配官方转录。
- **拟合。** 对两台识别器分别按原始分数做至多六组等频分箱。在箱内用八个按该引擎总体正确率分配的伪观测平滑正确率，再用相邻违背者合并算法拟合单调曲线。部署时在各箱代表分数之间插值。模型输出是开发数据上的正确率估计。[拟合脚本](../../calibrate_text_scores.py) · [单调概率校准论文](https://www.cs.columbia.edu/~djhsu/ML/handouts/zadrozny2002kdd.pdf) · [场景文字分数校准研究](https://link.springer.com/chapter/10.1007/978-3-031-25069-9_18)
- **防止开发集自拟合。** 四个历史批次轮流留一。每张图用于选门槛的概率都由其所在批次之外的数据拟合。用这些跨批预测计算 Brier 分数和分箱校准误差。门槛选定后才用四批全部开发数据拟合最后的两条曲线。

384 张开发图中有 169 张进入双识别器校准。Brier 分数是正确概率估计与 0/1 结果之间的平均平方误差，ECE 是分箱后概率与实际正确率的加权绝对差。下表用原分数除以 100 作为未经校准的对照。

| 识别器 | 原分数 Brier ↓ | 跨批校准 Brier ↓ | 原分数 ECE ↓ | 跨批校准 ECE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Tesseract | 0.1614 | 0.0121 | 0.3400 | 0.0026 |
| PP-OCR | 0.2718 | 0.1492 | 0.3100 | 0.0900 |

这些数值对应「Tesseract 分数低、两台引擎有分歧」的子集。该子集里 Tesseract 恰好完全正确的样本很少，拟合曲线的较低概率对应这一筛选条件。

## 分歧规则与新留出对比

首轮为空时沿用原方案，PP-OCR 候选至少两个字母或数字且行分数达到 60。首轮达到 70 分时继续直接保留首轮。有实际分歧时，按归一化 Levenshtein 编辑数分流。单字符分歧的校准规则可结合分歧字符证据与 Tesseract 视图票差，多字符分歧比较两台引擎的校准分数并考虑编辑比例。低于开发校准样本最低原始分数的 PP-OCR 候选保留首轮。两台识别器维持 CPU 离线工作，整图增强默认关闭笔画保护。

新留出集取 96 张 TextOCR 实拍照片，每张一个暗文字区。选图排除前七轮全部 1,680 张候选，并筛查解码像素相同和感知哈希近重复的照片。开发完成并冻结后，在相同自动增强结果和选区上配对运行现行规则与候选规则，按图轮换计时顺序。CER 为累计字符编辑数除以参考字母数字总数。误替换指采纳 PP-OCR 后的字符错误比首轮多，另单列原本完全正确被改错的次数。[留出清单与筛选协议](holdout/README.md)

默认启用条件在留出测试前固定。CER 或误替换次数至少一项改善，两项及原本完全正确被改错的次数均不得增加。空结果补救须逐图一致，平均 CPU 选区耗时最多增加 5%。

### 开发集选出的门槛

| 分歧类型 | PP-OCR 完全正确概率估计下限 | PP-OCR 对 Tesseract 的概率优势下限 |
| --- | ---: | ---: |
| 单字符 | 20% | 10 个百分点 |
| 多字符 | 10% | 10 个百分点 |

两类都要求原始 PP-OCR 分数位于开发已覆盖的下限 21.28 及以上。开发选择中，单字符方案只用校准行级分数，继续运行一次 PP-OCR。全开发集拟合后，PP-OCR 曲线最低概率约 14.60%，Tesseract 最高约 3.08%。因此多字符分支的概率条件会放行所有达到原始分数下限、符合现有候选资格的分歧。这条分支的效果主要来自恢复原 60 分门槛以下的候选。[冻结曲线与规则](dev/selection.json) · [单字符和多字符规则网格](dev/policy_grid.csv)

| 开发集跨批预测（384 张，2,146 个参考字符） | 现行规则 | 校准分流 |
| --- | ---: | ---: |
| CER ↓ | 14.91% | 13.33% |
| 字符编辑数 ↓ | 320 | 286 |
| 误替换 ↓ | 5 | 5 |
| 把原本完全正确改错 ↓ | 2 | 2 |

跨批预测下，单字符分歧的编辑数从 13 降到 12，多字符分歧从 208 降到 175。[开发集汇总](dev/development_summary.csv) · [逐图跨批概率](dev/development_per_photo.csv) · [校准指标](dev/calibration_metrics.csv)

## 复现

开发命令复用上轮公开的逐图分数和编辑计数，核对四份开发清单和固定模型信息。留出命令使用新的冻结清单实际调用两台识别器。在 Windows 项目根目录运行。Tesseract 通过原项目约定的位置加载，其他位置可用 `--tesseract` 和 `--tessdata` 指定。模型和数据齐备后可以离线执行。[固定 Tesseract 版本与权重](../mill-ocr/README.md#复现)

```powershell
$python = '.\.venv\Scripts\python.exe'
$replay = '.\results\ppocr-calibrated-replay'
& $python -m pip install -r .\requirements-ppocr.txt
& $python .\prepare_ppocr.py
& $python .\prepare_ppocr_calibrated_holdout.py --output "$replay\holdout\manifest.csv"
& $python .\benchmark_ppocr_calibrated.py --phase development --output "$replay\dev"
& $python .\benchmark_ppocr_calibrated.py --phase holdout --manifest "$replay\holdout\manifest.csv" --selection "$replay\dev\selection.json" --output $replay
```

[留出集重建脚本](../../prepare_ppocr_calibrated_holdout.py) · [双识别器配对评测脚本](../../benchmark_ppocr_calibrated.py)
