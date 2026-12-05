# 低照度增强研究调研与亮度色度分离去噪

## 论文与项目改进

| 研究 | 论文做法与可落地的方向 |
| --- | --- |
| SNR-Aware（CVPR 2022） | 用局部信噪比引导短距离卷积和长距离 Transformer 融合。本项目复用已有的局部噪声统计，让提亮后预计更明显的彩噪获得更高的处理权重。[原文](https://openaccess.thecvf.com/content/CVPR2022/html/Xu_SNR-Aware_Low-Light_Image_Enhancement_CVPR_2022_paper.html) |
| Retinexformer（ICCV 2023） | 先用照明信息提亮，再恢复低照或提亮过程中出现的退化。这与项目用同一张最终增益估计噪声放大幅度的思路相符。[原文](https://openaccess.thecvf.com/content/ICCV2023/html/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.html) |
| HVI / CIDNet（CVPR 2025） | 构造 HVI 色彩空间，并对亮度和颜色分别建模。受此启发，新模式在项目原有的亮度与色差表示中分离两类去噪控制，继续复用轻量 CNN。[原文](https://arxiv.org/abs/2502.20272) |
| Multinex（CVPR 2026） | 用轻量网络融合解析的照明和颜色先验，论文给出了约 700 参数的 Nano 版本。适合后续作为轻量外部基线，在相同配对数据和 CPU 环境中比较。[原文](https://arxiv.org/abs/2604.10359) |
| MR. Illuminate（CVPR 2026）与 FoCo（CVPR 2025） | 前者用预训练扩散模型先验改善低照图像，后者用视觉基础模型在训练阶段提供指导。项目后续可先用大模型做离线训练监督，再单独测量它对小模型和下游识别的收益。[MR. Illuminate](https://github.com/joshua-cho-story/MR-Illuminate) · [FoCo 原文](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_Improving_Visual_and_Downstream_Performance_of_Low-Light_Enhancer_with_Vision_CVPR_2025_paper.html) |

## 新模式与工程加速

旧区域 CNN 的预测先经亮度结构门控，再同时用于亮度和色度。若画面存在清晰的亮度纹理，但纹理内部仍有明显彩噪，亮度门控会一并压低色度去噪。新增模式沿用旧 CNN 的曝光和亮度去噪，独立计算色度调节。它从原有网格特征中取出乘过曝光增益的对角 Haar 色差幅度 `n`，用 `n / (n + 3/255)` 作为处理权重。色度滤波继续按红、蓝色差的局部方差保护颜色边界。网络权重沿用区域 CNN，新增可训练参数为 **0**。

桌面菜单选择「自动融合 · 亮度色度分离去噪」。在「去噪强度」页可对比亮度和色度的实际调节图。将「独立彩噪抑制」设为 0，可逐像素恢复区域 CNN 的输出。将「区域调节强度」设为 0 则回到原自动融合。命令行算法名为 `unified_split_chroma`，导出中包含 `regional_chroma_control.png`。系统默认仍使用自适应 Retinex。

自引导滤波中引导图与待滤波图相同，均值和二阶矩各计算一次即可。实现用两路统计代替原来的四路，长边超过 1400 像素时还复用一次下采样的结果。使用旧实现和新实现交错运行 28 对历史照片，两种模式的输出 RGB 与全部诊断逐元素一致。[引导滤波原文](https://people.csail.mit.edu/kaiming/eccv10/index.html) · [实现](../../algorithms/filters.py) · [逐图计时](fast-path.csv)

| 模式 | 加速前（ms/张） | 加速后（ms/张） | 耗时下降 |
| --- | ---: | ---: | ---: |
| 自适应 Retinex | 250.01 | 231.18 | 7.53% |
| 区域 CNN | 268.96 | 250.18 | 6.98% |

## 评测方法

- **开发验证。** 沿用区域 CNN 已有的 94 对验证图，仅在这批图上比较新增强度 0、0.5、1.0。高频色差误差均值依次为 1.5151、1.4782、1.4634。强度 1.0 的高频误差最低，低频色差误差均值略降，整图 SSIM 保持在 0.7465，确定它为新模式的默认强度。[开发集逐图结果](development.csv)
- **新增留出。** 从 LSRW 的 Huawei、Nikon 组按固定分段位置各取 12 个新场景。24 对清单在候选算法运行前冻结，通过与 689 张历史参考做的近重复筛查。两类设备分组在项目此前实验中出现过。这轮测的是同设备分组的新场景。[抽样和数据校验](../noise-split-data/README.md)
- **历史回归。** 另跑此前的 28 对实拍图和固定的 37 个局部选区。墙面与其他平坦物体检查颜色，文字及纹理检查亮度边缘。这部分用于回归验证。
- **控制变量与指标。** 两方案逐图检查最终增益、实际亮度去噪权重和亮度调节图完全相同。整图报告 PSNR 和 SSIM。色差诊断在参考图局部 RGB 方差最低的 40% 像素上统计，分开衡量局部高频色差误差和低频色差误差，以同时观察细小彩斑和缓慢变化的颜色偏差。色差误差单位为等效 8 位像素值。95% 区间采用按场景配对的 5,000 次 bootstrap。
- **计时。** AMD Ryzen 7 9700X，Python 3.12.6，NumPy 2.5.5，OpenBLAS 单线程。预热后两种方法交错独立运行三次，每张取中位数，再按场景平均。计时覆盖增强及其诊断图生成。

## 新留出组结果

| 指标（24 对逐场景平均） | 区域 CNN | 亮度色度分离 |
| --- | ---: | ---: |
| 平坦区高频色差误差 ↓ | 1.0624 | **1.0413** |
| 平坦区低频色差误差 ↓ | 10.2048 | **10.1992** |
| PSNR（dB）↑ | 19.3950 | 19.3969 |
| SSIM ↑ | 0.65874 | 0.65903 |
| CPU 耗时（ms/张）↓ | **317.69** | 329.86 |

高频色差误差在 24/24 个新场景下降，平均下降约 2.0%，配对差的 95% 区间为 −0.0367 至 −0.0091。PSNR 和 SSIM 的变化很小。本次发布的计时中，新模式的逐图耗时差中位数为 +4.77 ms，均值为 +12.17 ms，均值的配对区间为 −1.94 至 +28.04 ms。两种模式的耗时受同机运行波动影响。实验覆盖两个来源组和最长边 800 像素的图像，部分配对存在位置或内容差异。文字识读仍需用文字标注验证。[逐图结果](new-scenes/per_image.csv) · [分组与配对汇总](new-scenes/summary.csv) · [运行校验值](new-scenes/run.json)

## 历史实拍回归

| 指标 | 选区 | 区域 CNN | 亮度色度分离 |
| --- | ---: | ---: | ---: |
| 墙面高频色差误差 ↓ | 9 | 1.1834 | 1.1377 |
| 墙面低频色差误差 ↓ | 9 | 17.9433 | 17.9410 |
| 文字边缘误差 ↓ | 10 | 16.0107 | 15.9994 |
| 纹理边缘误差 ↓ | 13 | 10.7559 | 10.7549 |

墙面高频误差平均下降 3.9%，9 个墙面均改善。文字边缘误差有 5 处下降、5 处上升。该指标沿用前一轮报告的 Rec.709 亮度权重，因此输出 RGB 的色度变化也可能造成分数的细小变化。两个方案的项目内部亮度控制经逐图检查完全相同。[局部与整图逐项结果](historical/per_image.csv) · [分组与配对汇总](historical/summary.csv) · [运行校验值](historical/run.json)

## 复现

在项目目录的 PowerShell 中运行。评测数据由脚本下载并核验，区域 CNN 权重和新模式随仓库提供。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\prepare_noise_split_test.py
& $python .\benchmark_noise_split.py --output .\results\noise-split-replay\new-scenes
& $python .\prepare_region_test.py
$old = Join-Path $env:TEMP 'retinex-region-test'
& $python .\benchmark_noise_split.py --data-root $old --rois "$old\rois.csv" --output .\results\noise-split-replay\historical
& $python .\benchmark_guided_filter.py --output .\results\noise-split-replay\fast-path.csv
```

自引导快路径复现需要 Git 历史中的 `38f38b9`。复现开发强度对比，先按[区域 CNN 开发数据准备步骤](../region-development/README.md#复现训练)运行两条数据准备命令，再执行 `benchmark_noise_split.py --development --output .\results\noise-split-replay`。

## 后续研究优先级

1. **测量跨亮度一致性。** 用 MILL 相同场景的多照度实拍测试同一物体在不同输入亮度下的输出亮度和色差。按设备和照度档分别报告，同一场景的多帧作为一个统计单位。[MILL，CVPR Findings 2026](https://arxiv.org/abs/2511.15496)
2. **做外部轻量基线和下游验证。** 以 Multinex-Nano 作为外部对照，用同一批冻结数据和相同的计时范围。另收集带文本转录的低照图片，以固定 OCR 的字符错误率评价文字可读性，和 SSIM、墙面彩噪误差分别报告。
3. **按需训练双输出小头。** 目前只为原 CNN 增加一条可解释的色度规则。可以基于相同曝光独立生成亮度与色度监督，再训练两个输出，同时保留现有可调模式用于消融。在新机型上检查是否比规则分支更稳定。
