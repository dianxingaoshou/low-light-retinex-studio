# 低置信选区的双预处理 OCR 补救

本文记录同一 Tesseract 引擎的历史双预处理试验。当前版本保留 Tesseract 首轮，并在弱读法时调用轻量 PP-OCR。[当前 PP-OCR 路由与实拍评测](../ppocr-routing/README.md)

整图「自动增强」保持关闭笔画保护。用户框选文字后，系统先按原有四视图方法识读，再决定是否补救。上一版要求保护图先与原判读一致，因此只能更换证据图。这一版允许在原判读较弱时用两张候选图交叉确认新的读法。[上一版选区保护结果](../stroke-roi/README.md)

本轮留出测试中，64/96 张触发补救，第一路均未达到采纳条件，最终字符错误率仍为 42.16%。选区平均耗时增加 54.17 ms。32 张原判读达到门槛的照片均未增加 OCR 调用。

## 补救条件

1. **只重试弱读法。** 原候选为空，或固定 Tesseract 分数低于 70 时进入补救。已有非空读法且分数至少为 70 时直接保留原结果。原有「待核对」标记仍随该判读显示。
2. **生成两张不同的候选图。** 灰度视图基于原增强，存在有足够形态证据的笔画时使用带局部保护增量的灰度，再做受限分位数拉伸。二值视图从原始选区估计明暗极性后，按邻域均值和标准差使用 Sauvola 局部阈值。两张候选沿用同一套缩放和填边。全图只增强一次，补救生成的图只作为选区 OCR 的证据。
3. **一致且分数足够才采纳。** 候选图必须像素不同，两次读取都必须有文字、分数至少为 80，且保留标点和大小写后读法相同；只归一化 Unicode 兼容形式和空白。第一路分数不足时提前终止；遇到同图、候选识读失败、分数不足或读法冲突，完整保留原结果。通过时显示较高分候选的读法及对应图像。原四视图与补救使用同一 OCR，完全相同的输入图复用本次调用中的读取结果。

70 和 80 是预先固定的同引擎分数门槛，两次读取共享同一 OCR 模型，可能产生相关错误。实测单独统计采纳后改善、退步和持平的选区。[选区预处理](../../algorithms/text_views.py) · [触发与交叉核验](../../text_recognition.py) · [桌面调用](../../processing.py)

## 相关研究

| 论文 | 与当前方案的关系 |
| --- | --- |
| Huang 等，*Scene Character Detection and Recognition with Cooperative Multiple-Hypothesis Framework*，IEICE Transactions，2013 | 用多种图像算子生成候选，再由 OCR 识读并加权投票。与这里的多预处理核验最接近。论文验证的是 ICDAR 2011 场景字符检测与识别。[论文](https://doi.org/10.1587/transinf.E96.D.2235) |
| Sauvola 和 Pietikäinen，*Adaptive document image binarization*，Pattern Recognition，2000 | 根据局部均值和方差为不同区域选择二值化阈值，为阴影和不均匀背景下的第二路图像提供方法依据。[论文](https://www.sciencedirect.com/science/article/pii/S0031320399000552) |
| Kim 等，*Hallucination-aware evaluation and confidence-guided selective routing for hybrid VLM-OCR*，IJDAR，2026 | ConfRoute 仅在初次 OCR 置信度较弱时调用额外模型，并分析准确率和耗时的取舍。本项目把触发思路用于本地同一 OCR 的两种输入。[论文](https://doi.org/10.1007/s10032-026-00620-7) |
| Fu 等，*When Enhancement Hurts Recognition*，ICPR 2026 International Workshops | 研究低照增强与识读的目标冲突，指出提升整体视觉质量可能压制识别依赖的笔画高频信息。这里以固定 OCR 的字符错误率来检验实际补救效果。[论文](https://doi.org/10.1007/978-3-032-39385-2_15) |

## 实拍留出协议

- 从 TextOCR 官方验证集中冻结 96 张实拍照片。排除前三轮全部 720 张候选，检查解码像素和感知哈希近重复。每张固定一个低亮度文字框，选图不依赖增强输出或 OCR。该集对应照片中较暗的文字区域，原数据未提供照度与拍摄时段。[冻结清单和去重](holdout/README.md) · [TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html)
- 算法在提交 `e2f566c` 冻结，门槛确定后才开始评测。整图长边最多 800 px，在同一原增强结果上投影固定文字框。两种流程共用 Tesseract 5.4.0、英文权重和单行 OEM 1、PSM 7。CER 为字符插入、删除和替换总数除以参考字符总数。
- 两种 OCR 流程各运行两次并交错轮换先后，单张取中位数。选区计时包含 OCR 和实际执行的预处理，整图增强单独计时。报告覆盖全部 96 张及触发补救的子集，逐图配对重采样 5,000 次计算区间。

## 实测结果

| 指标 | 原四视图 | 按需补救 |
| --- | ---: | ---: |
| 全组字符错误率（CER） | 42.16% | 42.16% |
| 字符编辑数 / 593 字符 | 250 | 250 |
| 整词正确 / 96 | 37 | 37 |
| 空结果 / 96 | 9 | 9 |
| 触发子集 CER（64 张，380 字符） | 64.74% | 64.74% |
| 选区平均耗时（ms） | 315.87 | 370.04 |
| 选区中位耗时（ms） | 305.50 | 375.48 |
| 选区第 95 百分位耗时（ms） | 362.54 | 435.73 |

64 张触发样本各增加 1 次灰度候选 OCR。所有第一路结果为空或低于 80，因此提前终止并逐张返回原结果。第二路未进入实际流程，采纳数为 0。32 张未触发样本没有生成补救图或调用额外 OCR。全部 96 张的最终转录逐字一致，待核对仍为 66 张。[OCR 明细](ocr_per_photo.csv) · [配对统计](ocr_paired.csv) · [路由明细](runtime_per_photo.csv)

平均选区耗时增加 54.17 ms（17.15%），95% 配对区间为 [+46.04, +62.12] ms。触发子集的平均耗时从 310.29 增至 392.04 ms。整图增强平均为 436.60 ms，单独计时。条件为 Ryzen 7 9700X 单线程，整图长边最多 800 px。[时延汇总](runtime_summary.csv) · [配对时延](runtime_paired.csv) · [环境和源代码哈希](run.json)

### 强制识读两张候选的诊断

主评测完成后，对同一批 64 张触发样本的两张候选图分别运行 OCR，以判断提前停止的影响。诊断沿用冻结的算法、样本、引擎和阈值，耗时单独排除。

| 读法或视图 | CER ↓ | 达到 80 分的样本 |
| --- | ---: | ---: |
| 原四视图判读 | 64.74% | 0/64 |
| 补救灰度候选 | 71.05% | 0/64 |
| 补救局部二值候选 | 70.79% | 1/64 |

64 对候选图的像素均不同，3 张得到一致的非空读法，0 张同时达到采纳条件。即使取消提前停止，这批留出样本的最终转录也不会改变。两种候选单独使用的 CER 均高于原四视图判读。[诊断汇总](diagnostic_summary.csv) · [诊断逐图结果](diagnostic_per_photo.csv)

## 复现

在历史发布提交 `d88aaa6` 运行以下命令，可以通过诊断脚本的源代码哈希检查。数据准备需要联网，获取固定 OCR 权重和照片后可以离线评测。整图默认增强、选区补救均执行在 CPU 上。

```powershell
$python = '.\.venv\Scripts\python.exe'
$results = '.\results\text-rescue-replay'
& $python .\prepare_text_rescue_holdout.py --output "$results\holdout\manifest.csv"
& $python .\benchmark_text_rescue.py --manifest "$results\holdout\manifest.csv" --output $results --max-edge 800
& $python .\diagnose_text_rescue.py --experiment $results
```

[OCR 安装配置](../mill-ocr/README.md#复现) · [评测代码](../../benchmark_text_rescue.py)
