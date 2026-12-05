# PP-OCR 替换规则的实拍留出集

本轮使用 TextOCR v0.1 官方验证分区的 96 张实拍照片及其人工转录，每张照片只取一个文字选区。先按往轮各自的固定前缀重建五轮各 240 张候选并排除全部 1,200 张。将剩余照片的 ID 加本轮固定前缀做 SHA-256 排序，取最前面的 240 张作为新候选。沿用前一轮的文字框几何与标签资格规则，每张照片取灰度中位数最低的合格文字框，再按各选区的灰度中位数升序选出 96 张。选图只使用原始照片、ID 和官方标注，未运行增强或 OCR。[TextOCR 官方数据](https://textvqa.org/textocr/dataset/) · [TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf) · [上一轮留出协议](../../ppocr-routing/holdout/README.md)

每个拟入选样本与此前五轮全部候选、以及本轮已入选的照片比较解码 RGB 指纹和感知哈希。解码像素相同或感知哈希汉明距离不超过 8 的样本跳过。所选文字区域可能受低照明或阴影影响，数据没有现场照度或拍摄时间标注。公开清单包含照片 ID、冻结坐标和校验值，原图与转录保留在缓存中。[冻结清单](manifest.csv) · [筛查与来源记录](selection.json)

240 张新候选均已取得，其中 209 张有合格文字框。96 个入选选区的灰度中位数介于 0.0039 和 0.2816，样本中位数为 0.1367，灰度归一化为 0–1。所有入选照片与筛查照片的最小感知哈希汉明距离为 14。五轮旧候选的 ID 校验值与上一轮记录一致，关闭网络请求后使用本地缓存重放，清单与筛查记录均逐字节一致。

从项目根目录运行数据准备脚本，可以重建清单与筛查记录。本地缓存齐备后，可以离线重放选样和评测。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_ppocr_guard_holdout.py --output .\results\ppocr-guard-replay\holdout\manifest.csv
```

[留出集准备脚本](../../../prepare_ppocr_guard_holdout.py)
