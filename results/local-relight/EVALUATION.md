# 局部补光的实拍评测口径

三种方案采用相同评测帧。原图用于对照，原项目模式为 `unified_split_chroma`，新增模式为 `unified_local_relight`。新增模式评估时将局部白平衡强度设为 0，以隔离补光权重的影响。增强结果统一量化为 8 位 RGB 再评测。

用 Rec.709 sRGB 加权亮度计算每个像素的邻域均值，盒式滤波半径为图像短边的 1.5%，取整且至少为 1。区域掩膜仅使用低照输入和参考帧，在三个方法间复用。

| 区域 | 固定定义 | 区域指标 |
| --- | --- | --- |
| 需提亮暗区 | 输入邻域均值 ≤ 0.30，参考邻域均值比输入至少高 0.09 | 相对参考亮度 MAE，输出相对输入的平均亮度提升 |
| 接近正常曝光区 | 输入和参考邻域均值均 ≥ 0.30，两者亮度差绝对值 ≤ 0.05 | 相对参考亮度 MAE，输出相对原图的亮度变化绝对值 |

每类掩膜至少覆盖 128 像素且达整图的 1%，不足时该帧不参与对应区域统计。`per_image.csv` 记录各有支持掩膜的覆盖比例，`summary.csv` 给出实际有支持的帧数。暗区应结合参考误差和实际提升一起解读。接近正常区也要同时读参考误差，单看对原图改动小不能判断增强质量。

整图报告 CIE Lab D65 ΔE76、RGB SSIM、归一化 L* 通道 PSNR、亮度 MAE 和亮度偏差。逐帧平均亮度比参照高 0.05 以上记为过亮，`local_overbright` 则记录逐像素亮度高出参考超过 0.05 的比例。光照档与设备内的结果先按场景平均。MILL 的同一物理场景中两台设备先各自汇总再等权合并，每个可用场景等权做配对 bootstrap，5,000 次重抽样报告 95% 区间。运行时间为三次交替顺序的增强耗时中位，排除读图、量化和指标计算，按帧均值汇总。MILL 和 LSRW 同机并行运行，耗时反映这次运行环境。

MILL 使用已有官方测试的 159 张低照图，属于历史对照。上游缺失的 DSLR Test13 Level 9 保持缺失。LSRW 使用本次事先冻结的新 48 对实拍，选样与掩膜都不使用候选输出。[MILL 数据协议](../mill/data/README.md) · [本轮 LSRW 留出集](data/README.md)

在 Windows 项目根目录执行以下命令复现。两次增强的固定参数、源码与权重的 SHA-256 都记录在对应的 `run.json` 中。图只使用 MIT 数据卡下的 MILL-s，每台设备预先确定按清单排序第一个场景 Test13，并展示同样的四个照度档。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\prepare_mill.py
& $python .\prepare_local_relight_test.py
& $python .\benchmark_local_relight.py --dataset mill --output .\results\local-relight-replay\mill --figures .\results\local-relight-replay\figures
& $python .\benchmark_local_relight.py --dataset lsrw --output .\results\local-relight-replay\lsrw
```
