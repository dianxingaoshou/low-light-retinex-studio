# 自动融合增强的实拍测试

[查看室内与夜景的实拍效果对比](#实拍效果对比) · [在 Colab 查看原测试集的三个样例](https://colab.research.google.com/github/dianxingaoshou/low-light-retinex-studio/blob/main/results/unified/view_test_examples.ipynb)

## 独立实测结果

相对上一版规则约束 CNN，自动融合在 47 对留出图上将平均 PSNR 提高 0.255 dB，平均 SSIM 提高 0.0022，过亮仍为 3 张，过暗减少 2 张。CPU 耗时增加 1.17 毫秒/张（0.66%）。

| 方案 | 过亮 | 过暗 | PSNR ↑（dB） | SSIM ↑ | 耗时（ms/张） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 自适应 Retinex（默认） | 2 | 34 | 16.397 | 0.6467 | 171.60 |
| 仅改曝光规则 | 2 | 35 | 16.223 | 0.6464 | 174.14 |
| 规则约束 CNN | 3 | 34 | 16.347 | 0.6544 | 177.68 |
| 自动融合 | 3 | 32 | **16.602** | **0.6566** | 178.85 |

| 采集组 | 图像对数 | PSNR 差，新版减上一版（dB） | SSIM 差，新版减上一版 | 过暗张数，上一版 → 新版 |
| --- | ---: | ---: | ---: | ---: |
| SICE | 23 | +0.348 | +0.0085 | 19 → 17 |
| Huawei | 12 | +0.189 | −0.0021 | 8 → 8 |
| Nikon | 12 | +0.141 | −0.0053 | 7 → 7 |

PSNR 在 39/47 张上提高，配对差的 95% 区间为 +0.137 至 +0.373 dB。SSIM 在 26/47 张上提高，区间为 −0.0042 至 +0.0093；其平均收益主要来自 SICE，两个设备组都有轻微回落。整图过亮的是与上一版相同的 3 张，局部偏亮像素占比从 6.09% 升至 6.48%。单看 46 张输入偏暗的照片，PSNR 从 16.595 升至 16.855 dB，SSIM 从 0.6552 升至 0.6575，过亮仍为 2 张。[逐图原始指标](per_image.csv) · [分组汇总](summary.csv) · [配对差及区间](paired_comparison.csv) · [偏暗输入子集](darker_inputs_summary.csv) · [版本与校验值](run.json)

![各图输出与参考图的平均亮度偏差](exposure_bias.png)

### 查看这 47 对中的具体照片

笔记本按测试清单顺序取每组的第一对，现场并排展示输入、四种算法的输出和参考图。在 Colab 中选择「运行时 → 全部运行」即可，只下载这三对照片。下表列出同一批样例的已发布成绩，方便核对。[在 Colab 运行](https://colab.research.google.com/github/dianxingaoshou/low-light-retinex-studio/blob/main/results/unified/view_test_examples.ipynb) · [笔记本源码](view_test_examples.ipynb) · [逐图成绩](per_image.csv)

SICE 和 LSRW 的作者发布页提供了数据下载，未列明照片的公开再分发许可。笔记本在读者运行时获取并校验原图。[SICE 作者页](https://github.com/csjcai/SICE#dataset) · [LSRW 作者页](https://github.com/JianghaiSCU/R2RNet#dataset)

| 固定样例 | PSNR（dB），约束 CNN → 自动融合 | SSIM，约束 CNN → 自动融合 |
| --- | ---: | ---: |
| SICE-5 | 15.793 → 15.753 | 0.5958 → 0.5694 |
| Huawei-00052 | 23.978 → 24.482 | 0.8839 → 0.8768 |
| Nikon-66 | 14.445 → 14.450 | 0.2618 → 0.2674 |

## 实拍效果对比

以下两组补充照片可以直接在 GitHub 上看图。每组均由相机在同一场景拍下短曝光和较长曝光两帧。四种算法只读取短曝光输入，使用平台默认参数，较长曝光帧用于参照。两帧统一缩放到 800 × 600，以下数值在完整图像上计算。在这两组照片上，默认 Retinex 和仅改曝光规则各自生成的 8 位 PNG 像素完全相同。上方 47 对的统计沿用原清单。

### 逆光室内 · 暗部提亮后，墙面还有多少彩噪？

| 短曝光输入 · 1/250 秒 | 自动融合 | 较长曝光实拍 · 1/15 秒 |
| :---: | :---: | :---: |
| ![短曝光，窗户明亮而室内近黑](figures/window-input.png) | ![自动融合后红色扶手椅和窗边人台可见](figures/window-adaptive_unified.png) | ![实拍参照，墙面呈暖色，窗外高光很亮](figures/window-reference.png) |
| 7.127 dB · 0.1175 SSIM | **12.473 dB · 0.5754 SSIM** | 计算指标所用的参照 |

| 自适应 Retinex（默认） | 仅改曝光规则 | 规则约束 CNN（上一版） |
| :---: | :---: | :---: |
| ![自适应 Retinex 提亮室内并放大了墙面噪点](figures/window-adaptive.png) | ![规则版室内输出](figures/window-exposure_rule.png) | ![约束 CNN 的室内输出](figures/window-constrained_cnn.png) |
| 11.943 dB · 0.3407 SSIM | 11.943 dB · 0.3407 SSIM | 12.369 dB · 0.5273 SSIM |

**局部放大**取自窗户左边同一块墙面和人台，四幅从左到右依次为默认 Retinex、仅改规则、约束 CNN、自动融合。前两幅的墙面布满红绿噪点，后两幅更平滑。融合版比上一版的整图 SSIM 提高了 0.0481，但与较长曝光相比，室内仍偏暗，墙面也偏绿。

![同一处 180 × 180 像素裁切，依次展示默认、规则、约束 CNN、自动融合的墙面彩噪与人台轮廓](figures/window-detail.png)

摄影为 Axel Jacobs，Nikon Coolpix 995，f/7.7、ISO 100。原照经等比缩放、增强和局部裁切，本组 PNG 沿用 CC BY-SA 2.0。[短曝光原图](https://commons.wikimedia.org/wiki/File:HDRI_Sample_Scene_Window_-_03.jpg) · [参照原图](https://commons.wikimedia.org/wiki/File:HDRI_Sample_Scene_Window_-_07.jpg) · [图片许可](https://creativecommons.org/licenses/by-sa/2.0/)

### 城市夜景 · 看拱门的暗部，也看穹顶的高光

| 短曝光输入 · 1/4 秒 | 自动融合 | 较长曝光实拍 · 2.5 秒 |
| :---: | :---: | :---: |
| ![夜景短曝光，拱门与楼体暗，穹顶被灯光照亮](figures/arch-input.png) | ![自动融合增强后可看清拱门两侧楼体](figures/arch-adaptive_unified.png) | ![较长曝光的拱门夜景，法院立面部分高光发白](figures/arch-reference.png) |
| 11.856 dB · 0.1636 SSIM | 19.354 dB · 0.7279 SSIM | 计算指标所用的参照 |

| 自适应 Retinex（默认） | 仅改曝光规则 | 规则约束 CNN（上一版） |
| :---: | :---: | :---: |
| ![自适应 Retinex 的拱门夜景](figures/arch-adaptive.png) | ![规则版的拱门夜景](figures/arch-exposure_rule.png) | ![规则约束 CNN 的拱门夜景](figures/arch-constrained_cnn.png) |
| 18.721 dB · 0.7069 SSIM | 18.721 dB · 0.7069 SSIM | **19.407 dB · 0.7286 SSIM** |

增强后，拱门轮廓和两侧楼体更清楚。短曝光输入原本记录下的法院立面明暗仍可分辨，较长曝光帧的立面中央更接近白色。融合版与上一版肉眼差别很小。以较长曝光帧为参照，这一张里上一版的 PSNR 高 0.053 dB，SSIM 高约 0.0007。

摄影为 Kevin McCoy，Canon PowerShot S3 IS。原照经等比缩放和增强，本组 PNG 沿用 CC BY-SA 3.0。[短曝光原图](https://commons.wikimedia.org/wiki/File:StLouisArchMultExpEV-1.82.JPG) · [参照原图](https://commons.wikimedia.org/wiki/File:StLouisArchMultExpEV%2B1.51.JPG) · [图片许可](https://creativecommons.org/licenses/by-sa/3.0/)

要复算本节，安装项目依赖后在仓库根目录运行 `.\.venv\Scripts\python.exe -m results.unified.render_public_examples`。脚本从随仓库提供的四张输入及参照 PNG 重新生成八张算法输出和室内细节图，并打印整图 PSNR、SSIM。[生成脚本](render_public_examples.py) · [查看原尺寸 PNG](figures/)

## 一张图只重建一次

输入先经过现有 Retinex 分析，得到光照、基础增益和分亮度的噪声估计。融合版在需要放大的暗部采样，比较平坦区域的亮度波动与色差波动，并结合原有 Haar 噪声估计，决定哪些阴影可以补光、哪些区域需要加强降噪。轻量 CNN 在粗网格上提出修正，规则对预计亮度设置上限。去噪和颜色合成使用同一张最终增益图，高增益且色差信号较弱的区域会减弱彩噪。整个过程只分析一次场景、执行一次 CNN 前向并重建一次。运行时复用原有的 1,637 参数 CNN 权重。

冻结配置为 `shadow_lift=0.60`、`headroom=0.04`、`floor_scale=1.30`、`chroma_damping=0.80`。0.04 是额外补光的网格预算参数，输出和参考图的误差仍需实测。融合强度为 0 时逐像素还原原自适应算法。

## 比较口径

本轮以上一版规则约束 CNN 为主要对照，同时运行默认的自适应 Retinex 和仅改曝光规则的版本。四种方法使用同一输入、各自默认参数和平台的公开增强入口。发布依据是融合后平均 PSNR 与 SSIM 是否同时上升，并检查整图过亮张数和处理时间。耗时以规则约束 CNN 为基准，继续使用 10% 作为增幅参考。

四种方案的输出都与同尺寸 RGB 参考图直接比较。使用 0 至 1 编码亮度，平均输出亮度高于参考超过 0.05 计为过亮，低于参考超过 0.05 计为过暗。另统计亮度高于参考超过 0.10 的像素比例。每张图的权重相同。配对差值的 95% 区间采用分组配对自助抽样，种子 2411，重复 5,000 次。

## 数据与计时

SICE 按场景取单张真实包围曝光输入，与作者从多曝光融合及 HDR 结果中筛选的参考图比较。华为、尼康组使用 LSRW 的实拍低照和正常曝光配对。新清单固定取样规则并与之前所有开发与测试参考图查重。这是同一批数据来源中的新图测试；SICE 镜像缺少完整的逐图相机型号。[数据清单与选取规则](DATA.md) · [SICE 原作者](https://github.com/csjcai/SICE) · [LSRW 原作者](https://github.com/JianghaiSCU/R2RNet)

按固定规则共得到 47 对。评测前发现 46 张输入的整图均值低于参考，SICE-49 虽归入镜像的 `low` 文件，却明显过曝，均值 0.9703，参考为 0.4135。保留该图作为边界输入计入主表，同时单列其余 46 张的比较。

输入和参考同样缩放至长边 800 像素。四种方案在 AMD Ryzen 7 9700X 上预热后，每张图、每个方法独立运行四次，轮换先后顺序，取各自四次的中位数。报告的毫秒数为这些逐图中位数的平均，包含算法和中间图计算。缩放、读写文件、绘制界面和计算指标均在计时区间之外。

## 复现

在仓库根目录用 PowerShell 执行。需 Python 3.12，安装步骤见[项目首页](../../README.md)。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\prepare_exposure_data.py
& $python .\prepare_constrained_test.py
& $python .\prepare_constrained_test.py --unified
$test = Join-Path $env:TEMP 'retinex-fusion-test'
& $python .\benchmark_exposure.py --unified --manifest .\results\unified\test.csv --data-root $test --output .\results\unified --repeats 4
```

原始照片按固定版本从数据镜像获取。额外安装 Matplotlib 后，在评测命令上追加 `--plot` 可以生成逐图亮度偏差图和各组首对照片的视觉对照图。

独立测试使用随仓库提供的冻结参数。复算开发阶段的候选比较可单独运行：

```powershell
$dev = Join-Path $env:TEMP 'retinex-exposure-data'
$previous = Join-Path $env:TEMP 'retinex-constrained-test'
& $python .\evaluate_fusion_development.py --previous-data $dev --previous-test $previous --output .\results\fusion-recheck
```

开发集使用 LOL 的 82 对验证图、先前的 LSRW 50 对及上一轮的 48 对实拍图，共 180 对。开发阶段按组检查相对约束 CNN 的过亮张数，并用 PSNR 和 SSIM 的配对差选定配置。[开发结果](../fusion-development/selection.json) · [融合实现](../../algorithms/fusion.py)
