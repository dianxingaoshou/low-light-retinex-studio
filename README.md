# 基于改进 Retinex 的低照度图像增强与去噪系统

本项目用于低照度照片的曝光校正与去噪，提供 PyQt5 桌面工作台、批处理 CLI 和可复现的实拍评测。核心增强与轻量 CNN 推理使用 NumPy 在 CPU 上运行，权重与代码一起分发。[项目设计方案](项目设计方案.md)

**区域去噪与细节保护**已接入自动融合。在算法菜单选择「自动融合 · 区域 CNN 去噪」，可与原自动融合及「自动融合 · 区域规则去噪」同步放大比较。三种模式使用相同的曝光增益，区域版根据暗部噪声和纹理调节去噪强度。默认算法仍为自适应 Retinex。

在 28 对新的实拍图上，相对原融合，区域 CNN 的墙面彩噪误差低 32.9%，纹理边缘误差低 4.1%，文字边缘改善不明显。整图 SSIM 从 0.6776 增至 0.6905，PSNR 从 17.733 降至 17.720 dB，平均每张多用 8.48 ms。[三种方案的实测、墙面与书名局部放大图](results/region-denoise/README.md)

| 短曝光输入 · 1/250 秒 | 自动融合 · 同一张输入 | 同机位实拍参照 · 1/15 秒 |
| :---: | :---: | :---: |
| ![短曝光下的室内，窗边人台和扶手椅几乎只剩轮廓](results/unified/figures/window-input.png) | ![自动融合提亮了红色扶手椅和墙面，窗外仍可见树叶](results/unified/figures/window-adaptive_unified.png) | ![较长曝光下墙面更亮，窗外高光更白](results/unified/figures/window-reference.png) |

增强后能辨认室内的红色扶手椅，墙面仍比实拍参照偏暗、偏绿。照片由 Axel Jacobs 拍摄，缩放及增强图沿用原许可。报告中还有同一区域的去噪放大图、城市夜景的四种算法对照，以及原测试集的三个可运行样例。[照片来源](https://commons.wikimedia.org/wiki/File:HDRI_Sample_Scene_Window_-_03.jpg) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) · [查看实拍效果对比](results/unified/README.md#实拍效果对比)

在独立的 47 对实拍图像上，自动融合相对上一版规则约束 CNN 的平均 PSNR 从 16.347 提高到 16.602 dB，SSIM 从 0.6544 提高到 0.6566，过亮同为 3 张，过暗从 34 张降至 32 张。同一台 CPU 的耗时从 177.68 增至 178.85 毫秒/张。PSNR 的分组均值均提高，SSIM 在 SICE 组上升、在华为和尼康组略降。[完整实验报告与复现步骤](results/unified/README.md)

## 启动

在 Windows 的项目目录打开 PowerShell，使用 Python 3.12 建立环境并启动。以后可直接运行最后一条命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\app.py
```

## 使用桌面端

选择「自适应 Retinex · 自动融合」即可运行一体化算法。它在同一条处理流程中估计光照、计算受规则约束的 CNN 增益，并根据暗部的噪声特征调整去噪。拖动“融合强度”可查看相对默认 Retinex 的变化。平台仍以原自适应 Retinex 启动，便于复现旧预设。

1. 导入单张、多张或一个文件夹，也可以把文件拖入窗口。文件夹导入读取当前层中的图像。
2. 默认使用「自适应 Retinex · 优化版」。算法菜单可选「规则曝光校正 · Retinex」「轻量 CNN 曝光校正 · Retinex」及「规则约束 CNN · Retinex」。三项均有“校正强度”滑条，0 复现默认算法的像素输出，1 使用完整校正。菜单还提供初版和 HE、CLAHE、Gamma、SSR、MSR、MSRCR。
3. 切换并排、滑动分割或多算法模式。在图上拖拽框选区域可同步放大，双击还原。调参后先显示缩略预览，再计算原尺寸结果。“增益图”页在各校正模式下并排显示最终增益和相对默认算法的修正量。灰色表示相同增益，黑色表示减少两档，白色表示增加两档，每档对应增益乘以或除以 2。“去噪强度”页可并排查看亮度去噪权重和放大后噪声估计。
4. 选取同尺寸、对齐的正常曝光参考图计算 PSNR 和 SSIM。LOE 以输入与输出为一对，NIQE 根据输出图像计算，需要至少两个有效的 96×96 图块。算法耗时记录增强计算时间，预览与参数调整可以复用缓存。
5. 点击「导出结果」保存 PNG、指标 CSV 与 JSON 预设。点击「批量处理」可对已导入的图像运行当前算法，汇总至 `summary.csv`。可选参考目录优先按完整文件名匹配，其次匹配唯一的同名文件。

输入支持 PNG、JPEG、BMP、WebP、TIFF 和 GIF。多帧文件读取首帧，灰度图转换为 RGB，透明图像使用黑底合成。每张图的上限为 1200 万像素且每边不超过 8192 像素。损坏或过大的图像会给出提示，批处理会记录该项并继续。

## 命令行

```powershell
.\.venv\Scripts\python.exe .\cli.py .\input.png --algorithm adaptive --output .\results
.\.venv\Scripts\python.exe .\cli.py .\input.png --algorithm adaptive_unified --output .\results
.\.venv\Scripts\python.exe .\cli.py .\input.png --algorithm exposure_cnn --output .\results
.\.venv\Scripts\python.exe .\cli.py .\input.png --algorithm constrained_cnn --output .\results
.\.venv\Scripts\python.exe .\cli.py .\inputs --preset .\preset.json --reference .\references --output .\results
```

CLI 读取同一套参数配置并调用同样的原始尺寸处理流程。单张导出包含 `enhanced.png`、`metrics.csv` 和 `preset.json`。Retinex 流程额外导出光照图、增益图、去噪权重和去噪后的图像。优化版还导出 `amplified_noise.png`，白色表示预计放大后的亮度噪声标准差达到或超过 0.12。增益图的灰度从 1 倍映射到预设中的增益上限。

`unified_local_cnn` 和 `unified_local_rule` 是两种区域去噪模式。「区域调节强度」设为 0 可逐像素恢复原融合版。桌面端“去噪强度”页和 CLI 导出的 `regional_denoise_control.png` 显示实际施加的区域调节量，中灰对应原融合，偏亮表示加强平滑，偏暗表示减弱平滑。

`adaptive` 对应默认算法，`proposed` 对应初版。已有的 JSON 预设可直接加载。`exposure_rule`、`exposure_cnn` 和 `constrained_cnn` 都额外导出 `exposure_correction.png`，与界面使用相同的灰度刻度。

## 优化版算法设计

1. **噪声感知光照估计。** 由 RGB 亮度与两个色差通道得到局部块的 Haar 差分。按亮度分档，从梯度较低的图块估计亮度和色度各自的噪声水平。初步抑制亮度噪声后，再以多尺度引导滤波估计光照。
2. **中间调和阴影双锚点。** 用有效图像区域的亮度百分位数估计场景曝光，纯黑边框与透明图合成后的黑底不参与曝光统计。两条单调曲线分别抬升中间调和更暗的阴影，并在达到各自的高光拐点后停止该段提亮。第 99 百分位提供线性光域的曝光约束。默认目标亮度为 0.5，增益上限为 20 倍。
3. **明暗混合场景局部补光。** 图像已有亮部时，从重叠区域的亮度百分位计算局部曝光。对区域增益和置信度插值形成连续增益场，补光集中在较暗且具有有效信号的区域，同时保护邻近亮部。
4. **局部噪声与增益联动。** 以 $G\sigma$ 近似像素提亮后的噪声标准差。去噪权重同时取决于这项风险和估计的局部信号方差。亮度和色度在不同尺度上分别平滑，避免用同一滤波强度处理噪点、彩斑与纹理。
5. **保色相合成。** 将去噪结果应用增益，再以目标亮度为中心等比例收缩超出色域的色差，保持色差方向并减少逐通道截断造成的色偏。

优化版使用 NumPy 在 CPU 上离线运行。初版保留了 8、32、64 像素半径的多尺度引导滤波、局部伽马增益和两档双边滤波，供并排比较。两版都会在长边超过 1400 像素时缩小光照估计并恢复到原尺寸。

### 可选的曝光校正

三种方案共享默认算法计算的光照、噪声和基础增益。规则版在低照画面中检查预计输出的平均亮度和第 90 百分位，对偏高的估计降低增益。原 CNN 版把输入亮度、光照、基础增益、预计输出亮度、预计放大后的噪声及全图统计汇入一个最多 12×16 格的粗网格，用一个 3×3 卷积和两个 1×1 卷积产生有符号的修正量。网络在运行时从本地载入随项目提供的 NumPy 权重。

规则约束 CNN 复用原有卷积权重，把规则输出作为测光基准，将 CNN 给出的修正分为整图和局部两部分。输入的亮度、噪声等统计偏离训练范围时，减少对整图提亮预测的依赖。亮部有单独的局部增益上限；如果预计的网格平均亮度超过规则给定的预算，就下调整张修正图。这项预算控制推理时可估计的亮度。与实拍参考图之间的误差由独立测试衡量。

在高增益暗部，新版还用较平坦区域的局部方差估计噪声下限，避免 JPEG 平区的相邻像素差过小导致去噪不足。可在“去噪强度”页查看相应的亮度去噪权重及放大后噪声估计。[开发集约束与去噪消融](results/constrained-cnn-development/calibration.json)

修正量在网格间平滑插值，并在原图已有亮部及原始增益接近 1 的像素处衰减。最终增益同时受校正强度、高光保护和增益上限约束。平台按最终增益重新计算去噪和保色相合成，三种方法都能导出实际施加的修正图。[算法实现](algorithms/exposure_correction.py)

### 规则约束 CNN 的独立评测

在 48 对未参与调参的实拍图上（SICE 24 对、Huawei 和 Nikon 各 12 对），规则约束 CNN 把旧 CNN 的过亮张数从 7 降到 5，与仅改曝光规则持平。新版相对规则版的平均 PSNR 从 16.468 升到 16.548 dB，SSIM 从 0.6370 升到 0.6514，CPU 耗时从 178.30 增到 178.54 毫秒/张。分组看，华为和尼康组的 SSIM 上升，SICE 组的 SSIM 下降。平台继续默认使用自适应 Retinex。[完整评测与对照图生成步骤](results/constrained-cnn/README.md)

### 原轻量 CNN 的三方案比较

用 LOL-v1 的 403 对图像训练轻量 CNN，82 对用于验证与校准。另在 LSRW 的 50 对真实图上以原始尺寸测试。以整图平均亮度高于参考图超过 0.05 为过亮，自适应 Retinex、仅改规则、CNN 分别出现 4、1、9 张。三者平均 PSNR 为 16.10、16.34、16.01 dB，CPU 耗时为 252.1、254.8、256.0 毫秒/张。规则更适合本次测试中的过亮问题；CNN 在这些跨设备图像上减少了过暗张数，但整体画质回落。[完整报告与对照图生成步骤](results/exposure-cnn/README.md) · [分设备结果](results/exposure-cnn/summary.csv)

## 性能验证

在 AMD Ryzen 7 9700X 上比较两版的默认参数。每张图独立运行三次，取纯算法耗时的中位数，再对同组图像求均值。PSNR、SSIM 和 MAE 在同尺寸的浮点 RGB 输出上计算，参考图仅用于评价。

| 场景 | 数量 | PSNR（dB）初版 → 优化版 | SSIM 初版 → 优化版 | MAE 初版 → 优化版 | 平均耗时（ms）初版 → 优化版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOL-v1 eval15 真实配对 | 15 | 14.11 → 17.11 | 0.5512 → 0.7564 | 0.2006 → 0.1371 | 260.67 → 84.09 |
| 模拟极暗 | 8 | 14.90 → 20.58 | 0.5431 → 0.8591 | 0.1781 → 0.0997 | 266.89 → 86.85 |
| 模拟高噪 | 8 | 16.19 → 20.73 | 0.6929 → 0.8577 | 0.1610 → 0.0966 | 265.93 → 86.96 |
| 模拟明暗混合 | 8 | 15.26 → 17.48 | 0.7843 → 0.8709 | 0.1362 → 0.1056 | 267.52 → 95.66 |
| 原曝光图像保真 | 8 | — | 0.9531 → 0.9941 | 0.0306 → 0.0177 | 264.86 → 96.65 |

真实图像组使用 LOL-v1 `eval15` 的 15 对 600×400 图像。其中 13 张 PSNR 上升，15 张 SSIM 上升。PSNR 下降的文件为 `179.png` 和 `780.png`，可在逐张结果中核对。采样来自该数据集的公开镜像。[LOL 数据集发布页](https://daooshee.github.io/BMVC2018website/) · [数据镜像](https://huggingface.co/datasets/apeanut/data4LLIE)

控制组使用 scikit-image 0.26.0 的 `brick`、`clock`、`grass`、`gravel`、`immunohistochemistry`、`moon`、`page` 和 `retina`。图像长边最多 640 像素，在线性光域模拟曝光衰减、光子噪声及读噪，再编码为 8 位 sRGB。原曝光组用于衡量处理引入的变化。[样图来源](https://scikit-image.org/docs/stable/api/skimage.data.html)

逐张指标保存在 `results/retinex-v2/`。传入低照度图和参考图文件夹可复现配对验证，省略 `--low` 则由参考图生成控制组。

```powershell
.\.venv\Scripts\python.exe .\benchmark_retinex.py --low .\eval15\low --reference .\eval15\high --csv .\results\retinex-v2\lol-v1.csv
.\.venv\Scripts\python.exe .\benchmark_retinex.py --reference .\sample-images --csv .\results\retinex-v2\simulated.csv
```

## 实现结构

| 模块 | 职责 |
| --- | --- |
| `algorithms/` | 手写基础滤波、色彩转换、经典基线与改进 Retinex，统一入口为 `enhance(image, algorithm, params)` |
| `metrics/` | PSNR、Gaussian SSIM、LOE、两尺度 NIQE |
| `image_io.py`、`processing.py` | RGB 归一化、预览缩放、中间结果缓存、参数预设及导出 |
| `gui/` | PyQt5 图像工作台、同步放大、后台预览与批处理 |
| `app.py`、`cli.py` | 桌面与命令行入口 |

初版的饱和度补偿默认为 0.3，锐化默认关闭。初版可选双边滤波或 NLM 的连续去噪强度，NLM 的块距离计算由 Numba 加速。

NIQE 随项目提供 UT Austin LIVE 发布的原始高斯模型参数，可离线计算。实现参考 Mittal、Soundararajan 和 Bovik 的原论文及软件发布，模型许可声明见 `metrics/NIQE-NOTICE.txt`。[NIQE 原论文](https://live.ece.utexas.edu/research/quality/niqe_spl.pdf) · [LIVE 软件发布](https://github.com/utlive/niqe)

