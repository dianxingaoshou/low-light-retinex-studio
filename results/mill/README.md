# MILL-s 跨照度稳定性、外部算法对照与文字识别

本轮将问题从单张图能否提亮，扩展到**同一场景的照度变动时，增强结果能否保持亮度与颜色稳定**。同时检查恢复后的细节能否被固定的文字识别器读出。

## 研究依据

- **MILL，CVPR Findings 2026。** 作者在固定相机参数下改变实物照度，指出低照增强方法在连续照度档上可能出现起伏。论文在 Retinexformer 的瓶颈引入照度预测，并用三元组损失约束场景表征。本项目把同场景约束加在轻量模型的输出曝光统计上，便于在 CPU 上验证和做消融。[MILL 原论文](https://arxiv.org/abs/2511.15496)
- **Multinex，CVPR 2026。** Nano 版本以多个解析光照和颜色先验为输入，融合到 Retinex 残差结构，官方模型实际含 696 个参数。在本轮作为冻结的外部轻量基线，使用作者用于跨数据集推理的无参照权重。[Multinex 原论文](https://arxiv.org/abs/2604.10359) · [官方实现](https://github.com/albrateanu/multinex)
- **Efficient LLIE，NTIRE 2026。** 挑战同时关注画质和部署约束。本项目另报告同一台 CPU 的处理耗时。各引擎分别运行，速度数字用于描述本机环境。[官方挑战报告](https://arxiv.org/abs/2605.02212)
- **CHROMA-MILL，2026 年 11 月预印本。** 作者通过多个校准光源、不同照度的 RAW 实拍与线性 RAW 混光研究联合低照增强和白平衡。作者在预印本标记已被 WACV 2027 接收。该路线适合进一步检验混合色温和局部偏色。目前的单标量曝光校正只控制强度。[CHROMA-MILL 预印本](https://arxiv.org/abs/2611.04092)

## 数据与指标

- **最终测试**使用全部 8 个官方测试场景（Test13–20）、Nikon D5200 与 Samsung Galaxy S7、Level 1 到 Level 10。两设备共 **159 张低照输入和 16 张参照**，分辨率 600×400。Level 11 是同机位最高照度参照。按作者说明，DSLR Test13 的 Level 9 文件缺失。逐档曲线保留其它可用的 Level 9；所有跨照度稳定性指标统一用 Level 1–8 和 10。
- **基线**包括低照原图、原区域 CNN、亮度色度分离版和 Multinex-Nano。参数和权重全部冻结。三个增强方法使用同一输入运行，以读回的 8 位 RGB PNG 做对照。Level 11 帧用于计算指标和展示。原图用于量化增强带来的变化。
- **参考保真**用 CIE Lab D65 的像素平均 ΔE76、归一化 L* 的 PSNR、RGB PSNR 与 SSIM。另报告 Rec.709 加权 sRGB 平均亮度偏差，输出减参照大于 0.05 记为过亮，小于 −0.05 记为过暗。该指标衡量与最高照度参照的差距。
- **稳定性**逐台设备、逐个场景计算跨照度的图像平均 L* 标准差，以及平均 (a*, b*) 在各档间的均方根漂移。两台设备同编号的照片合到一个物理场景后做配对 bootstrap。平均颜色可能抵消局部色偏，亮度波动小也可能始终偏亮，应同时阅读 ΔE76 和绝对亮度偏差。[数据、固定清单及许可](data/README.md)

## 新模型与消融

训练数据只用官方 30 个训练场景的两台设备，每个场景固定使用 Level 1、3、5、7、10。输入先走现有亮度色度分离版，从输入和基线输出取最大 RGB 的四个百分位，再加暗像素比例和高光比例。一组 11 个系数（含截距）预测有界的全图曝光残差。对照版拟合输出亮度与最高照度参照的误差，一致性版另外惩罚同设备、同场景的不同照度输出亮度偏离其组内均值。两版的特征、训练清单、回归强度和限幅均相同。

亮度训练目标是最大 RGB 第 70 百分位的对数优势值。输出以最大 RGB 值为基础作单调的软高光压缩，再对每个像素的三路 RGB 乘相同因子。纠偏限于 ±2 个 `log2-odds` 单位；这是显示域的校准量。模型推理只读单张输入及其增强结果，无需同一场景的多帧和照度标签。[原型和训练代码](../../mill_exposure_policy.py) · [训练后参数](policy.json)

在 42 个训练与验证布置上开展五折分组交叉验证。相同场景的两台设备、所有照度和名称只差 `_a` / `_b` 的采集变体始终在同一折，最终得到 **36 个分组**、420 张输入。表中是各组留折预测的均值。最终官方测试保持独立。

| 分组交叉验证 | 与参照的亮度绝对误差 ↓ | 跨照度亮度波动 ↓ |
| --- | ---: | ---: |
| 亮度色度分离版 | 0.5263 | 0.2213 |
| 曝光回归，无一致性项 | 0.4837 | 0.2207 |
| 曝光回归，有一致性项 | 0.4895 | 0.1407 |

同一组输入上，一致性项将训练目标尺度的波动相对无一致性项降低约 36%，绝对误差略升。以下最终测试用图像 L*、ΔE76 和亮度偏差进一步核验，避免只用训练目标衡量效果。[交叉验证逐帧](policy_cross_validation.csv) · [五折汇总](policy_cv_summary.csv) · [官方验证集结果](policy_validation.csv)

## 官方测试结果

| 冻结方法（159 张） | PSNR-L ↑（dB） | SSIM ↑ | ΔE76 ↓ | 过亮张数 ↓ | CPU（ms/张） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 低照原图 | 19.11 | 0.5726 | 15.54 | 0 | — |
| 原区域 CNN | 19.45 | 0.6001 | 15.03 | 77 | 121.90 |
| 亮度色度分离 | **19.47** | **0.6056** | **14.61** | 77 | 123.47 |
| Multinex-Nano | 13.78 | 0.5084 | 25.21 | 134 | **22.78** |

在 Level 1–3，亮度色度分离版相对低照原图将 PSNR-L 从 **12.45 提高到 18.54 dB**。在 Level 8–10，原图的 PSNR-L 为 **26.16 dB**，分离版降到 **19.29 dB**；该档的 47 张照片中，区域 CNN 和分离版各 27 张过亮，Nano 有 47 张过亮。三个冻结算法在较亮暗光输入上都有保护空间。本机 CPU 耗时均排除图像 I/O，各引擎在不同进程测量，数值用于描述本次运行。[逐帧结果](per_image.csv) · [两设备逐档和分段结果](summary.csv)

在共同照度档的 8 个场景上，分离版相对原区域 CNN 的平均色度漂移从 2.072 降到 2.019，场景配对差为 −0.054，95% 区间为 −0.090 至 −0.021。平均 L* 波动小幅增加（3.938 至 3.988），说明色度稳定性的改善没有带来曝光稳定性的同步提高。[逐场景稳定性](stability_per_scene.csv) · [配对差和区间](stability_paired.csv)

![两设备从最暗到较亮的亮度偏差和色差曲线](figures/illumination-curves.png)

### 一致性原型的留出消融

| 在 MILL 训练分组拟合的实验方法 | 官方测试平均 ΔE76 ↓ | 过亮张数 ↓ | 共同档位的平均 L* 波动 ↓ |
| --- | ---: | ---: | ---: |
| 亮度色度分离基底 | 14.61 | 77/159 | 3.99 |
| 曝光回归，无一致性项 | 17.31 | 105/159 | 6.46 |
| 曝光回归，有一致性项 | 18.06 | 113/159 | 6.37 |

一致性项相对无一致性项的 L* 波动差是 −0.087，8 场景配对 95% 区间为 −0.269 至 +0.059。共同照度下的颜色误差反而增加 0.782。开发交叉验证中亮度代理的下降未转化为官方测试上的画质改善，原型保留作研究对照。[原型逐照度曲线](figures/policy-curves.png)

## 固定文字 OCR

参考低照文字识别研究，选区依据最亮实拍图中的可见拉丁文字人工冻结。三种增强图和原图共用坐标与 Tesseract 5.4.0 的固定模型及配置，报告字符错误率（CER）和整行匹配。MILL 的 99 个裁切观测来自 3 个物理场景、10 个设备图像上的文字选区。补充的 Cambridge 评测独立统计，包含 4 个物理场景的 14 个选区。[低照文字识别论文](https://openaccess.thecvf.com/content/WACV2024/papers/Nguyen_Diffusion_in_the_Dark_A_Diffusion_Model_for_Low-Light_Text_WACV_2024_paper.pdf) · [OCR 标注、协议与预处理](../mill-ocr/README.md)

| 方法 | MILL 字符错误率 ↓ | MILL 整行正确 | Cambridge 字符错误率 ↓ | Cambridge 整行正确 |
| --- | ---: | ---: | ---: | ---: |
| 低照输入 | 89.47% | 1/99 | 49.56% | 3/14 |
| 原区域 CNN | 87.08% | 5/99 | 66.37% | 2/14 |
| 亮度色度分离 | 87.92% | 5/99 | 66.37% | 2/14 |
| Multinex-Nano | 93.82% | 0/99 | 42.48% | 3/14 |

Tesseract 在 MILL 的最亮参照上也只完整识别了 1/10 行，说明这些包装小字、曲面和反光超出了该配置的稳定识别范围。Cambridge 组上，两种区域方法的 CER 上升，Nano 的 CER 下降。两组的结果支持把 OCR 当作独立任务评测，便于发现画质指标遗漏的问题。[MILL 文字局部图](../mill-ocr/example.png) · [Cambridge 文字局部图](../mill-ocr/cambridge/example.png)

## 下一步可以验证的研究假设

眼下主要瓶颈是**识别何时该补光以及补光应作用于哪里**。可学习一个按局部照度和细节可靠性选择增强幅度的门控，在较亮区域允许回到原图。训练时同时约束亮度偏差、颜色误差和少量高质量文本标注，验证时拆分极暗、中暗及接近正常曝光，检验改动能否在保留暗处收益的同时减少较亮档过曝。另可用 CHROMA-MILL 的校准混合光区分「颜色失真来自曝光还是来自光源」，在局部白平衡模块上报告光源角误差和色差。两项路线均应保留独立相机和场景测试。

## 实拍图

每张拼图固定使用官方测试编号最小的 Test13，展示 Level 1、4、7、10。每一行是同一张输入的不同处理，最右为 Level 11 实拍参考。可观察第 1 档几乎消失的背景纹理，以及较亮档中纸花和气球的颜色。图片统一缩小以用于页面展示，像素评分使用原始 600×400。原照片来自 Pilligua 等发布的 MILL-s 数据，按其数据卡的 MIT 标注署名。[数据作者与许可](data/README.md) · [手机对照图](figures/smartphone-comparison.png)

![DSLR Test13 的四档照度、三种增强输出和 Level 11 参考](figures/dslr-comparison.png)

## 复现

在 Windows 的仓库根目录运行。数据为作者发布的两份固定归档，完整下载约 422 MiB。桌面项目环境沿用 `requirements.txt`。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-mill'
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\prepare_mill.py --root $data --development
& $python .\benchmark_mill.py predict --data-root $data
& $python .\mill_exposure_policy.py train --data-root $data --output .\results\mill-replay
& $python .\mill_exposure_policy.py predict --data-root $data --output .\results\mill-replay
```

外部方法使用单独的 Python 3.12 环境。官方源码和权重按非商业许可使用，读者从作者处获取。脚本会核验作者的源文件、配置与权重哈希。运行时固定 CPU 单线程，按作者模型路径反射补边到 32 的倍数并裁回输入尺寸。三个样例与作者的预处理及输出量化逐像素核对。

```powershell
$nanoEnv = Join-Path $env:TEMP 'retinex-multinex-venv'
$upstream = Join-Path $env:TEMP 'retinex-multinex-official'
py -3.12 -m venv $nanoEnv
$nanoPython = Join-Path $nanoEnv 'Scripts\python.exe'
& $nanoPython -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $nanoPython -m pip install numpy==2.5.4 Pillow==13.0.0 PyYAML==6.0.2 einops==0.8.1
git clone https://github.com/albrateanu/multinex.git $upstream
git -C $upstream checkout --detach e15790a963935569fff1ba6a8b0d33a791765749
& $nanoPython .\run_multinex_mill.py --upstream $upstream --data-root $data
& $python .\benchmark_mill.py score --data-root $data --output .\results\mill-replay --extra-method mill_policy_single --extra-method mill_policy_consistent
& $python .\render_mill_report.py --data-root $data --output .\results\mill-replay\figures
```

如需复现曲线，给绘图环境安装 `matplotlib==3.10.8`，并给最后一条命令加 `--summary .\results\mill-replay\summary.csv`。可用 `mill_exposure_policy.py image --output .\results\mill --input .\photo.png --save .\calibrated.png` 试跑原型，适用性以实拍报告为准。[外部模型与计时环境](multinex_run.json) · [固定 OCR 复现](../mill-ocr/README.md)
