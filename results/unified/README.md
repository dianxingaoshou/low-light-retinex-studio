# 自动融合增强的实拍测试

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
