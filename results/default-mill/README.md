# 默认自动增强的同批实拍对照

本轮把当前桌面和 CLI 默认的整图增强与自适应 Retinex、官方 Multinex-Nano 放在同一批实拍照片上评测。低照原图列为输入基线，各方法使用默认参数或指定的官方权重。选择性补光、亮度色度分离和自动局部白平衡均在默认入口内运行，整图笔画保护按当前发布设置关闭。 [默认入口](../../algorithms/registry.py) · [融合实现](../../algorithms/fusion.py)

## 数据与评测口径

- **固定实拍。** 沿用 MILL-s 官方测试的 8 个物理场景、Nikon D5200 与 Samsung Galaxy S7 两台设备，共 159 帧 600 × 400 的低照 PNG。每台设备、每个场景对应最高照度的 Level 11 参照。同一场景的不同设备和照度属于相关观测。清单与图像哈希逐一校验，测试图已经用于历史研究，本轮作为同批回归。 [冻结清单](../mill/data/test.csv) · [缺失帧和数据来源](../mill/data/README.md)
- **方法。** `auto` 与 `adaptive` 都从项目的 `enhance` 入口使用各自默认配置。Multinex-Nano 使用官方 696 参数架构、固定提交和跨数据集 NoRef 权重，反射补边至 32 的倍数并裁回原尺寸。三种输出都量化为 8 位 RGB PNG 后计算指标。 [官方权重配置与核验](../../run_multinex_mill.py)
- **指标。** PSNR-L 使用 Lab 明度，SSIM 使用 RGB，ΔE76 计算各像素的 Lab 色差。输出相对 Level 11 参照的平均亮度偏差大于 +0.05 记为过亮，小于 −0.05 记为过暗。总体表按帧汇总，配对区间先把同场景的差值汇总为一个观测，再对 8 个物理场景做 5,000 次配对重采样。
- **耗时。** 在 AMD Ryzen 7 9700X 上，同一 Python 进程内令各方法在 CPU 单线程运行，预热后按帧与轮次轮换顺序，每帧每法三次取中位数。核心耗时从已解码的 RGB8 到输出 RGB8。文件链路耗时还包括读取、解码输入 PNG 和在内存编码输出 PNG 字节。模型加载、启动、实际写出文件、指标计算、桌面绘制和 OCR 另计。时延 P95 是逐帧中位数分布的第 95 百分位。 [逐次计时](runtime_trials.csv) · [冻结环境和代码校验值](run.json)

## 实测结果

| 同批 159 帧 | PSNR-L（dB）↑ | RGB SSIM ↑ | ΔE76 ↓ | 过亮 / 过暗 | 核心均值 / P95（ms/帧） | PNG 链路均值 / P95（ms/帧） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 低照原图 | 19.11 | 0.5726 | 15.54 | 0 / 111 | — | — |
| 自适应 Retinex | **20.06** | **0.6107** | **14.31** | 63 / 10 | 74.40 / 82.12 | 90.93 / 98.64 |
| 当前默认 Auto | 19.26 | 0.5909 | 14.66 | 64 / 10 | 149.49 / 156.92 | 166.31 / 174.20 |
| Multinex-Nano | 13.78 | 0.5084 | 25.21 | 134 / 16 | **22.51 / 23.47** | **40.10 / 41.40** |

相对自适应 Retinex，Auto 的平均绝对亮度偏差由 0.04985 降到 0.04529，手机过亮从 5 降到 1 帧，单反过亮从 58 增到 63 帧。整批的 PSNR-L 与 SSIM 均以自适应版较高。按 8 场景配对，Auto 相对自适应版的 PSNR-L 差为 −0.81 dB，95% 区间 [−1.11, −0.47] dB。Auto 相对 Nano 的 PSNR-L 差为 +5.47 dB，95% 区间 [+4.72, +6.19] dB，过亮少 70 帧，核心耗时多约 126.98 ms/帧。 [逐帧成绩](per_image.csv) · [分档与设备汇总](summary.csv) · [场景配对区间](paired.csv) · [时延分布](runtime_summary.csv)

![两台设备各档位的 PSNR-L、平均亮度偏差及同批热态时延](figures/illumination-and-runtime.png)

图中 Level 1–3 的平均 PSNR-L 原图为 12.45 dB，Auto 为 17.92 dB，自适应版为 19.52 dB。Level 8–10 的 Auto 为 20.04 dB，自适应版为 19.77 dB，原图为 26.16 dB。较亮档中，已接近参照的输入仍值得进一步控制增强幅度。绿色带显示 ±0.05，曲线表示逐档平均，帧数由逐帧统计。 [分档数据](summary.csv)

![固定 Test13 的双设备实拍原图、自适应 Retinex、Auto、Nano 和同机位参照](figures/test13-comparison.png)

两台设备各展示 Level 1 与 Level 10，同尺寸缩略图沿用原显示亮度。手机 Level 10 的 Auto 平均亮度偏差为 +0.028，自适应版为 +0.039。单反 Level 1 的 PSNR-L 以本帧 Nano 的 19.25 dB 较高，默认 Auto 为 13.82 dB。 [固定样张逐帧记录](per_image.csv) · [实拍归属与许可](../mill/data/README.md)

## 复现

从仓库根目录运行。数据准备和官方源码、权重只需获取一次。外部模型的依赖可以安装在临时评测环境，桌面环境仍使用项目的 `requirements.txt`。

```powershell
$benchEnv = Join-Path $env:TEMP 'retinex-default-mill-venv'
$data = Join-Path $env:TEMP 'retinex-mill'
$upstream = Join-Path $env:TEMP 'retinex-multinex-official'
$predictions = Join-Path $env:TEMP 'retinex-default-mill-outputs'

py -3.12 -m venv $benchEnv
$benchPython = Join-Path $benchEnv 'Scripts\python.exe'
& $benchPython -m pip install numpy==2.5.4 Pillow==13.0.0 numba==0.68.1 PyYAML==6.0.2 einops==0.8.1 matplotlib==3.10.8
& $benchPython -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $benchPython .\prepare_mill.py --root $data
if (-not (Test-Path $upstream)) {
    git clone https://github.com/albrateanu/multinex.git $upstream
}
git -C $upstream checkout --detach e15790a963935569fff1ba6a8b0d33a791765749
& $benchPython .\benchmark_default_mill.py --data-root $data --upstream $upstream --predictions $predictions
& $benchPython .\render_default_mill_comparison.py --data-root $data --predictions $predictions
```

逐图 PNG 写到 `$predictions`。报告只附固定样张拼图、统计和复现脚本。MILL-s 数据由 Pilligua 等发布，数据卡标注 MIT。Multinex 的源文件与权重按作者的非商业许可从上游取得。 [MILL-s 作者及数据许可](../mill/data/README.md) · [Multinex 作者仓库](https://github.com/albrateanu/multinex)
