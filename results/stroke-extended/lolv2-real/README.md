# LOL-v2-Real 实拍配对回归

使用 LOL-v2-Real 的 100 个测试对，编号 `00690–00789`。暗图与同名正常曝光参考均为实拍。数据出处为 IEEE TIP 2021 年 *Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement*，下载使用与作者公开数据对应的固定镜像修订 `db2979107f7c22d372c6e4f1b06fd6203069af0a`。镜像以 `Test/Input` 和 `Test/GT` 分别存放暗图和正常曝光参考。冻结清单记录 200 个路径以及每张图片的 SHA-256。 [论文](https://doi.org/10.1109/TIP.2021.3050850) · [作者项目和原始下载入口](https://github.com/flyywh/CVPR-2020-Semi-Low-Light#detailed-guidance) · [固定测试镜像](https://huggingface.co/datasets/okhater/lolv2-real/tree/db2979107f7c22d372c6e4f1b06fd6203069af0a/Test) · [清单](test.csv)

100 个测试对共用 43 张哈希不同的参考图。逐图均值描述完整测试集，配对区间对参考哈希组等权抽样，用于控制同一参考下多个曝光输入的相关性。组数为不同参考图数量。

## 与项目历史数据的重叠

LOL-v2-Real 与项目训练曝光 CNN、区域 CNN 时用过的 LOL-v1 存在明显重叠。解码成 RGB 后，对 LOL-v2-Real 测试集的 143 张哈希唯一文件和本地 LOL-v1 开发文件逐一核对，有 126 张的 RGB 像素与 LOL-v1 开发文件完全相同。

另按项目既有的感知哈希方法，将正常曝光参考与存档的历史参考比较。40 个参考组与 LOL-v1 开发来源的感知哈希距离为零。采用项目原有的 ≤8 位剔除阈值，只有 9 个测试对、3 个参考组通过筛查。因此完整 100 对只适合作回归，筛查后的子组用于小样本敏感性检查。[历史指纹](../../region-denoise/prior_phash.csv) · [逐对筛查](overlap_audit.csv) · [筛查后清单](screened_test.csv)

官方 VE-LOL-L CapFull Test 的 100 对图像与本次 LOL-v2-Real 镜像按输入和参考的 SHA-256 一一对照，全部相同。汇总中只计一次。[VE-LOL 作者项目](https://flyywh.github.io/IJCV2021LowLight_VELOL/) · [跨数据集核验](../ve-lol-cap/cross_dataset_audit.json)

## 评测协议

三列分别对应原图、自动增强关闭笔画保护、自动增强开启笔画保护。读取原尺寸照片，沿用前轮固定参数、RGB PSNR、SSIM、CIE76 和过亮定义。每张增强计时轮换顺序运行两次取中位数，计时覆盖增强 API，排除图像读取、指标计算和保存。

## 实测

| 范围 | 指标 | 原图 | 关闭 | 开启 |
| --- | --- | ---: | ---: | ---: |
| 100 对全部测试帧 | RGB PSNR（dB）↑ | 9.7182 | 20.7493 | 20.7520 |
| | SSIM ↑ | 0.19885 | 0.76086 | 0.76210 |
| | CIE76 色差 ↓ | 36.4574 | 14.0769 | 14.0757 |
| | 过亮帧 ↓ | 0/100 | 15/100 | 15/100 |
| | 增强耗时（ms/张）↓ | — | 368.34 | 373.22 |
| 9 对筛查后帧 | RGB PSNR（dB）↑ | 9.4159 | 18.8731 | 18.8746 |
| | SSIM ↑ | 0.11433 | 0.69979 | 0.70053 |
| | CIE76 色差 ↓ | 38.0169 | 22.0887 | 22.0875 |
| | 过亮帧 ↓ | 0/9 | 2/9 | 2/9 |
| | 增强耗时（ms/张）↓ | — | 318.91 | 341.27 |

全量开启笔画保护后，SSIM 在 85/100 张中上升，参考组等权平均差为 +0.00128，95% 自举区间为 [0.00083, 0.00180]。PSNR 的参考组平均差为 +0.0033 dB，95% 区间为 [−0.0074, 0.0122]。筛查后的 9 张 SSIM 都略升，3 个参考组只能说明这几个场景的表现。全量增强平均多 4.88 ms（1.32%）。[整体汇总](summary.csv) · [全量逐图](per_image.csv) · [全量配对统计](paired_summary.csv) · [筛查后子集汇总](screened/summary.csv) · [子集配对统计](screened/paired_summary.csv)

## 复现

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-lolv2-real'
$report = '.\results\stroke-extended\lolv2-real'
$replay = '.\results\stroke-extended-replay\lolv2-real'
& $python .\prepare_lolv2_real.py --root $data --audit-output $replay
& $python .\benchmark_extended_quality.py --data-root $data --manifest "$report\test.csv" --output $replay
& $python .\benchmark_extended_quality.py --data-root $data --manifest "$report\screened_test.csv" --output "$replay\screened"
```
