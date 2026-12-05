# CHROMA-MILL 彩光回归

沿用此前固定的作者 Test15 清单。24 张图共享一个静物布置，包含 Nikon 和手机两台设备、16 张单光源实拍和 8 张作者按实拍线性叠加的混色。这里考察以前没有比较过的笔画保护开关。混色权重在空间上恒定，此组可检查统一彩光与补光失配，不能代表同一张图内多个区域的不同色温。[数据来源、参考及缩放](../../chroma-mill/data/README.md) · [论文](https://arxiv.org/abs/2611.04092) · [冻结清单](test.csv)

RGB PSNR、SSIM、CIE76 和过亮以同设备最亮的白光拍摄作为参考。白平衡诊断另计算与**同一照度档的白光帧**之间的 Lab a*/b* 均方根误差，距离不含 L* 分量。各项都是同一输入逐张比较三种方案。计时单独测量增强，开关以相反次序运行两次。只有一个布置，配对统计不生成跨场景区间。

| 指标 | 原图 | 关闭笔画保护 | 开启笔画保护 |
| --- | ---: | ---: | ---: |
| RGB PSNR（dB）↑ | 17.7558 | 13.8394 | 13.8377 |
| SSIM ↑ | 0.55740 | 0.52168 | 0.52196 |
| CIE76 色差 ↓ | 24.7048 | 47.6137 | 47.5802 |
| 同档白光 a*/b* RMSE ↓ | 16.3979 | 50.7664 | 50.7242 |
| 过亮帧 ↓ | 0/24 | 12/24 | 13/24 |
| 平均增强时间（ms/张）↓ | — | 251.82 | 266.08 |

开启后 24/24 张同档白光色差略降，SSIM 在 18/24 张略升。两组增强输出的 PSNR、SSIM、色差都弱于原图，过亮帧明显更多。笔画保护带来的小幅变化没有解决这组彩光下已有的补光和颜色偏差。从绝对分数来看，应把该组视为彩光失败案例。[逐图数据](per_image.csv) · [指标与时延汇总](summary.csv) · [增强开关差值](paired.csv)

## 复现

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-chroma-mill'
& $python .\prepare_chroma_mill.py --root $data
& $python .\benchmark_extended_quality.py --data-root $data --manifest .\results\stroke-extended\chroma-mill-sample\test.csv --output .\results\stroke-extended-replay\chroma-mill-sample
```
