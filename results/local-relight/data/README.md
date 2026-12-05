# 局部补光新增实拍留出集

本组从 LSRW 固定版本中另选 48 对真实低照与正常曝光配对，Huawei、Nikon 各 24 对。取样独立于候选算法的输出、指标及人工观感。两组设备此前在本项目实验中出现，本批新增的是场景。[LSRW 原论文](https://arxiv.org/abs/2106.14501) · [作者数据入口](https://github.com/JianghaiSCU/R2RNet#dataset) · [固定镜像版本](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405)

## 抽样与查重

1. 固定目录 `data1/Training data/{Huawei,Nikon}/{low,high}`。分别按数字编号排序两组 2,450、3,150 对照片，将各组等分为 12 段，在每段依次取该段 **3/8 和 7/8** 位置最近的样本。两个取样位置与以前使用的 1/8、1/4、1/2、3/4 区分开，段内等距时先检查编号较小者。先处理 Huawei 再处理 Nikon。每设备先处理 3/8 位置的 12 段，再处理 7/8 位置的 12 段。
2. 对每个候选的原始参考图计算 63 位 DCT 感知哈希，依次与冻结的历史参考库及本批已纳入的参考比较。汉明距离 ≤ 8 判为近重复，按同一段的距离顺序检查下一候选。历史库包括上一轮以前的 689 条记录、上一轮新增的 24 条记录，以及 MILL 官方训练、验证和测试的 100 张设备参考。感知哈希可筛查近似构图，相同地物的不同拍摄视角仍可能通过。
3. 核验源 JPEG 的 SHA-256，按 EXIF 方向转正、Pillow Lanczos 等比缩放到最长边不超过 800 像素并导出 8 位 RGB。冻结每对的源文件与像素哈希。图像对齐相关性仅描述样本，不参与筛选。[冻结样本](test.csv) · [采样及查重日志](data-audit.json) · [解码 RGB 哈希](prepared_pixels.csv)

48 个首选均通过 813 条历史参考与本批内部的查重，查重最小汉明距离分别为 14 和 18。参考图与低照图的低分辨率对数亮度梯度相关系数中位数为 0.871，最低为 −0.0201。指标会受配对错位或场景变化影响，主结果保留按规则预先选定的全部照片。

## 复现

在仓库根目录运行 PowerShell。脚本只需下载冻结的原始帧；本地缓存通过原文件哈希核验后会被复用。导出的 `test.csv` 包含本机 PNG 文件的校验值，供增强评测脚本读取。原始照片与完整增强输出只保存在本机缓存。

```powershell
$data = Join-Path $env:TEMP 'retinex-local-relight-test'
.\.venv\Scripts\python.exe .\prepare_local_relight_test.py --root $data
```

源码保留了冻结前的选样逻辑。重新审计选样时需先准备历史 `retinex-region-test` 与带 `--development` 的 `retinex-mill` 数据。冻结清单在仓库中存在时，脚本拒绝用重新选样覆盖。比对 [早期记录](../../region-denoise/prior_phash.csv) 和 [上一轮抽样](../../noise-split-data/data-audit.json) 可追溯历史指纹。
