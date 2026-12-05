# SICE Paired 低曝光实拍评测

数据取自 SICE Part1 的固定 SICE Paired 镜像，使用镜像标为 `test` 的全部 58 对。各组输入照片来自真实多曝光序列，参照由多曝光融合并经原作者筛选。镜像以预设序列索引提取低曝光帧，评测采用镜像现成的配对。原始图像长边在 1920–6000 像素之间，输入和参照使用同样的 Lanczos 插值，将长边统一缩放为 800 像素。冻结清单同时记录源 JPEG 的 LFS SHA-256 和实际输入评测的 PNG SHA-256。[IEEE TIP 2018 论文](https://doi.org/10.1109/TIP.2018.2794218) · [作者数据页](https://github.com/csjcai/SICE#dataset) · [固定镜像版本](https://huggingface.co/datasets/okhater/SICE_paired/tree/650562af9ded33074c7b4dcf871d9c12a9c1446d) · [冻结清单](test.csv)

58 个参考文件的 SHA-256 各不相同。本项目已有历史参考图指纹共 661 个，包括训练、选模和先前评测。按沿用阈值，参考图 63 位 DCT pHash 与历史任一参照的汉明距离 ≤8 即归入历史重合组。这一定义发现 47 对，其中 44 对距离为 0，3 对为 2。筛查后 11 对距离均 ≥18。镜像内两两最小距离为 18。全量测试作为含旧场景的回归，另按事先固定的相同阈值报告 11 对结果。感知哈希不能确认不同构图是否来自同一地点。[历史指纹](../../region-denoise/prior_phash.csv) · [逐图筛查](reference_audit.csv) · [筛查后清单](screened_test.csv)

| 范围 | 笔画保护 | RGB PSNR ↑ | SSIM ↑ | CIE76 色差 ↓ | CPU 平均耗时（ms/图） |
| --- | --- | ---: | ---: | ---: | ---: |
| 58 对全量 | 关闭 | 16.36412 | 0.751316 | 17.56095 | 460.80 |
| 58 对全量 | 开启 | 16.36706 | 0.755628 | 17.55916 | 491.53 |
| 11 对筛查后 | 关闭 | 16.72721 | 0.760752 | 17.95095 | 448.11 |
| 11 对筛查后 | 开启 | 16.72658 | 0.761544 | 17.95102 | 477.76 |

筛查后 11 对中，9 对的 SSIM 提高，平均增加 0.000792，按图片组配对重采样的 95% 区间为 +0.000240 至 +0.001334。PSNR 和色差接近持平。两版都低于所给融合参照亮度超过 0.05 的图像为 11/11，平均处理耗时增加约 6.6%。结果说明这一组与融合参考相比仍偏暗，笔画处理对已配准的整体结构指标影响很小。这里没有独立人工文字转录，评价限于参考图画质与运行时间。[全量逐图指标](per_image.csv) · [全量汇总](summary.csv) · [筛查后汇总](screened/summary.csv) · [筛查后差值与区间](screened/paired_summary.csv)

## 复现

默认用单线程 CPU，每张增强各运行两遍，轮换两种方案的执行顺序，取中位数，读图和评分不计入。筛查版报告直接按清单从同一次计时的结果中筛行。复跑筛查清单也可核对画质。文件校验以本次生成 PNG 所用的 Pillow 版本为准。

```powershell
$python = '.\.venv\Scripts\python.exe'
$siceData = Join-Path $env:TEMP 'retinex-stroke-sice-paired'
& $python .\prepare_stroke_extended_pairs.py --dataset sice-paired
& $python .\benchmark_extended_quality.py --data-root $siceData --manifest .\results\stroke-extended\sice-paired\test.csv --output .\results\sice-replay
& $python .\benchmark_extended_quality.py --data-root $siceData --manifest .\results\stroke-extended\sice-paired\screened_test.csv --output .\results\sice-screened-replay
```
