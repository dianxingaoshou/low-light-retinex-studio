# sRGB-LSMI 实拍空间混光补充评测

本组考察真实双光源在画面不同位置贡献不同时，固定白平衡模块能否降低颜色误差。源图由 Nikon D810 单次拍摄真实多灯场景，来自 ICCV 2025 发布的 sRGB-LSMI。输入为作者统一生成的 Daylight（5500 K）白平衡预设。目标由同场景的实拍图和色卡生成，再由作者按像素匹配多灯输入的亮度。它可用来衡量白平衡误差，照度档位与曝光收益仍用 MILL 和 CHROMA-MILL 评价。[sRGB-LSMI 数据与目标生成](https://color.cvc.uab.cat/revisitingmiwb/) · [原始 LSMI 的拍摄协议](https://openaccess.thecvf.com/content/ICCV2021/html/Kim_Large_Scale_Multi-Illuminant_LSMI_Dataset_for_Developing_White_Balance_Algorithm_ICCV_2021_paper.html)

作者 Nikon ZIP 的 split 文件为空。本项目先枚举具有 `_12_D_CS.png` 输入和 `_12_GT_AS.png` 对应目标的 955 个编号，以数值排序后等分成 6 段，每段取中点编号。取样与冻结依据归档目录和文件名。六个场景参考帧间的最小 63 位感知哈希距离为 28，各对图保留作者发布的 920 × 614 像素。清单中的 `level=1` 是评测索引。`reference` 和 `wb_reference` 都指向同一个等亮白平衡参照。[已冻结场景](test.csv) · [归档成员和校验值](sources.csv)

原 LSMI 数据以 CC BY-NC 4.0 发布。本仓库记录公开归档路径、选样、SHA-256 和逐图指标。复现脚本从作者的 Nikon ZIP 取 12 个必须的成员并校验 CRC32 和 SHA-256。完整归档约 11.4 GB，复现使用 HTTP Range 获取已知位置的文件数据。[作者 Nikon 归档](https://datasets.cvc.uab.cat/color/srgb-lsmi-nikon.zip) · [LSMI 许可](https://github.com/DY112/LSMI-dataset#-dataset-license)

## 固定白平衡实测

| 方案（6 个场景） | ΔE00 ↓ | 色度 a*b* RMSE ↓ | PSNR-L ↑（dB） | 绝对亮度偏差 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 输入 | 12.652 | 21.182 | 30.229 | 0.02505 |
| 输入加局部白平衡 | 11.123 | 18.179 | 30.207 | 0.02296 |
| 原亮度色度分离 | 14.178 | 23.740 | 26.045 | 0.02783 |
| 联合局部补光与白平衡 | 12.108 | 19.863 | 27.157 | 0.01634 |

对白平衡响应最直接的比较是同一输入加局部白平衡前后。ΔE00 下降约 12.1%，场景配对差的 95% 区间为 −2.485 至 −0.730。PSNR-L 的差异为 −0.022 dB，亮度保真接近输入。联合方式改善了原分离版的色差和亮度误差；保留输入亮度并只校正白平衡，得到此组更低的色差和更高的 PSNR-L。场景、设备和输入预设均固定，应把结果作为真实空间混光的补充证据。[逐图指标](per_image.csv) · [配对区间](paired.csv) · [运行记录](run.json)

## 复现

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-spatial-mixed-wb'
& $python .\prepare_spatial_wb_test.py --root $data
& $python .\benchmark_chroma_mill.py --data-root $data --manifest "$data\test.csv" --output .\results\spatial-mixed-wb-replay
```
