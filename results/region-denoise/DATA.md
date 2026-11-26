# 区域去噪实拍测试数据

本轮冻结 28 个场景，每个场景使用一张实拍短曝光输入和一张同场景实拍参照。三种算法共用同一批 800 像素长边的 RGB 图像。测试图及裁切坐标在评测前确定，取样与标注均未使用三种算法的输出、指标或排序。[场景清单](test.csv) · [裁切清单](rois.csv)

| 来源 | 对数 | 取样与参照 |
| --- | ---: | --- |
| LSRW Huawei | 12 | 新场景，低照和正常曝光实拍配对 |
| LSRW Nikon | 12 | 新场景，低照和正常曝光实拍配对 |
| Cambridge Canon EOS 1000D | 4 | 室内静物包围曝光，固定选短曝光和中间曝光帧 |

## 场景怎样进入测试集

LSRW 来自固定版本的数据镜像。分别将 Huawei 的 2,450 个、Nikon 的 3,150 个训练目录文件名按数字排序，等分为 12 个区间，取每个区间四分之三位置最近的样本，等距取较小序号。之前两批实验分别取了二分之一、四分之一位置。本项目只读本次选中的新照片用于测试；上游目录中的 “Training data” 是原发布者的目录名。Huawei 和 Nikon 是原始设备分组，下载的 JPEG 未保留这 24 对的逐图相机型号。[LSRW 原作者](https://github.com/JianghaiSCU/R2RNet#dataset) · [固定镜像](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405)

Cambridge 在同一镜头位置拍摄了短、中、长曝光帧。取作者 `exposure_stacks_part1.zip` 中 `complex` 类全部四个场景的静止 `ground_truth/jpg` 序列。每场景固定用第 1 帧输入和第 3 帧作参照。前三组均为 1/8 秒与 1/2 秒，第四组为 1/125 秒与 1/30 秒。这里的参照是单张相机曝光。数据集还提供有运动的序列与融合 HDR 成品。该设备与室内静物布置为本次新增，四张图的相同相机和布置限制了该组外推范围。[原作者数据与许可](https://doi.org/10.17863/CAM.6881) · [数据集随附说明](https://api.repository.cam.ac.uk/server/api/core/bitstreams/7c8a4d30-77f8-4af3-b377-1fb3ad35be5d/content)

用参考图的 63 位 DCT 感知哈希筛查近重复，汉明距离不高于 8 视为重复。历史指纹包括 LOL 的 485 张训练/验证参照和 15 张诊断参照、之前的 LSRW Eval 50 张、前两批实拍测试的 48 和 47 张、先前的 14 张控制实验原图以及公开报告里的 2 张曝光参照，共 661 项。28 个预定场景全部通过。与历史参照的最小距离为 16，本批场景两两间的最小距离为 18。哈希筛查识别相近构图，无法排除相同建筑或街区的不同视角。[历史指纹](prior_phash.csv) · [核验记录](data-audit.json)

## 裁切如何标注

先检查缩放后的输入与参照，再由人工框出对应内容。辅助查看极暗输入时，仅为辨认物体临时拉伸显示对比度，测量与公开放大图都读取冻结的 RGB 像素。每一行描述一个矩形，原点在左上角，`x,y` 为包含的第一个像素，右边界与下边界分别为 `x+width`、`y+height`，均不包含。每类在一个场景中最多出现一次。

| 类别 | Huawei | Nikon | Canon | 合计 | 内容 |
| --- | ---: | ---: | ---: | ---: | --- |
| `wall` | 3 | 3 | 3 | 9 | 实际墙面中的平坦区域，用于观察色斑、彩噪 |
| `flat` | 3 | 2 | 0 | 5 | 屏幕、门板、柜板或天花板等平滑表面，单独统计 |
| `text` | 5 | 2 | 3 | 10 | 标牌、书名、书脊、报刊、漆桶或瓶身上的印刷字 |
| `texture` | 7 | 4 | 2 | 13 | 木纹、编织、砖缝、细条纹等重复结构 |

37 个框分布于 25 个场景。Huawei-00969、Nikon-984 和 Nikon-2822 保留在整图测试中，这三张存在内容辨认、失焦或配对差异，对其未指定局部测量框。LSRW 作者指出部分场景可能存在局部位移。28 对的低分辨率亮度梯度相关系数中位数为 0.9161，最低为 0.1412（Nikon-2822）。这个相关系数只辅助观察配对质量。文字和纹理处的参照误差也受拍摄噪声、焦距或拍摄位置变化影响。

公开放大图固定使用 Cambridge-01 的墙面、同图蓝色封面上的书名，以及 Cambridge-04 的藤篮编织纹理，见 `display=1`。这样可以同时观察颜色波动与笔画、纹理边缘。Cambridge 图片由 Kanita Karaduzovic-Hadziabdic、Jasminka Hasic Telalovic 和 Rafal K. Mantiuk 提供。原数据说明列有 © 2016 Kanita Karaduzovic-Hadziabdic；公开图对原实拍做了缩放、裁切与算法处理，沿用 CC BY 4.0。LSRW 的照片由复现脚本在本地获取。[各公开帧的许可与归档路径](public_sources.csv) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [原始论文](https://doi.org/10.1016/j.cag.2017.01.002)

## 获取与核对

在项目根目录运行以下命令，默认将照片放在系统临时目录的 `retinex-region-test`。脚本校验原始 JPEG 的 SHA-256，按 EXIF 方向转正，使用 Pillow Lanczos 等比缩放为 8 位 RGB，并核对每一帧解码像素的 SHA-256。输入与参照使用一致的尺寸。该目录下的 `test.csv` 记录本地 PNG 压缩字节的哈希，同时保存与仓库逐字节一致的 `rois.csv` 和 `public_sources.csv`。可将该目录同时传给基准程序的 `--manifest` 和 `--data-root`。[预处理实现](../../prepare_region_test.py) · [预期像素校验值](prepared_pixels.csv)

```powershell
.\.venv\Scripts\python.exe .\prepare_region_test.py
```

增加 `--check-selection` 可从固定镜像重新枚举所有 LSRW 文件，核对区间选样。Cambridge 通过 HTTP Range 只下载所需的 8 个 ZIP 成员；如已有完整原始压缩包，可附加 `--cambridge-archive <压缩包路径>`。原图 SHA、压缩包成员名与源路径均可在场景清单中核对。
