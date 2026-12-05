# 从未用于开发的 TextOCR 实拍留出

留出取自 TextOCR v0.1 官方验证分区，与上一轮测试共用数据来源，照片不同。先重建上一轮的固定候选排序，排除当时下载的全部 240 张照片，包括未用于当时计分的候选。再用新固定前缀对余下照片的 ID 做 SHA-256 排序，取前 240 张候选。按上一轮相同的图像尺寸、文字框几何和转录字符规则检查，先在每张照片只保留输入亮度中位数最低的合格文字框，再按亮度从低到高排序，选出通过去重的 96 张。排序中不使用增强结果、OCR 预测或分数。[TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) · [官方验证集说明](https://textvqa.org/textocr/dataset/) · [上一轮方案](../../stroke-extended/text/README.md)

每张入选照片与以前的 240 张候选和已入选照片做解码 RGB 精确比较及感知哈希比较。感知哈希使用去掉直流分量的 63 个低频 DCT 符号，汉明距离不超过 8 时排除。清单记录原始文件、解码像素和感知哈希；OCR 在完成整图增强后裁切冻结的坐标，识别同一矩形区域。数据包含混合照明和局部阴影下的真实文字。亮度取自输入像素，数据来源未提供现场照度和拍摄时间。[冻结清单](manifest.csv) · [来源、选择与核对记录](selection.json)

240 张新候选均已取得原图，其中 200 张有合格的文字框。选区亮度中位数范围为 0.009–0.217，96 张的中位数为 0.121。筛查时入选图像与任何较早处理候选的最低感知哈希汉明距离为 14。

准备数据仅在本机临时目录缓存官方 JPEG 和标注。发布结果保留样本指纹和选区坐标。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_stroke_holdout.py --output .\results\gated-replay\holdout\manifest.csv
```

[准备代码](../../../prepare_stroke_holdout.py)
