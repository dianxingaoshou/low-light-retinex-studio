# 亮度与色度分离去噪的新增实拍测试集

本次另外选取 LSRW Huawei 和 Nikon 各 12 个场景，共 24 对低照与正常曝光实拍照片。选择与查重只读取数据集目录和原始参考图。测试清单和解码像素哈希在运行候选算法前冻结。原算法的区域去噪测试仍保留原有 28 对场景，用来检查墙面、文字和纹理指标能否复现。[冻结的场景与原文件哈希](test.csv) · [解码 RGB 哈希](prepared_pixels.csv) · [查重和替补记录](data-audit.json)

## 取样

1. 在固定数据版本上，分别将 Huawei 的 2,450 个和 Nikon 的 3,150 个配对文件名按数字排序，并按数量等分成 12 个区间。区间按固定顺序处理，先 Huawei 后 Nikon。
2. 每个区间按距八分之一位置的距离由近到远检查候选，等距时先检查编号较小者。用参考图的 63 位 DCT 感知哈希筛查近重复，汉明距离不高于 8 判为近重复。历史库包括上轮留存的 661 个指纹和上轮 28 张参考图的指纹，也逐一检查与本轮已接受参考图的距离。若有近重复，检查同一区间内的下一个候选。
3. 对最后选定的原始文件核对 SHA-256，按 EXIF 方向转正，统一用 Pillow Lanczos 等比缩放到最长边不超过 800 像素，保存为 8 位 RGB。保留全部通过近重复筛查的预定配对，配对相关性用于描述数据特征。来源均为 LSRW 的发布分组，结论覆盖这批设备和场景。感知哈希能够识别近似构图，仍可能漏过同一地物的不同角度。[LSRW 作者项目](https://github.com/JianghaiSCU/R2RNet#dataset) · [固定数据版本](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405) · [历史指纹表](../region-denoise/prior_phash.csv) · [上轮场景清单](../region-denoise/test.csv)

24 个区间首选均通过查重。与 689 张历史参考图的最小感知哈希距离为 14，本批内部的最小距离为 20。低分辨率亮度梯度相关系数中位数为 0.8849、最低为 0.2457，提示个别配对的内容或位置存在差异，全部按固定规则纳入统计。两组都来自此前见过的设备系列，新增的是场景。[查重记录](data-audit.json) · [逐图配对信息](test.csv)

## 在本地准备数据

在仓库根目录的 PowerShell 中运行。脚本只下载清单中的照片，校验原始文件和解码后的像素，并生成包含本地 PNG 哈希的评测清单。已通过原始文件校验的缓存会被复用。

```powershell
$data = Join-Path $env:TEMP 'retinex-noise-split-test'
.\.venv\Scripts\python.exe .\prepare_noise_split_test.py --root $data
```

照片保存在本地数据目录，供实验脚本读取。仓库提供清单、预处理实现与校验值。[数据准备脚本](../../prepare_noise_split_test.py)
