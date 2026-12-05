# 双识别器置信度校准的实拍留出集

本轮留出集使用 TextOCR v0.1 官方验证分区，每张照片取一个文字选区。按前七轮各自固定的前缀依次重建每轮 240 张候选，对照已发布的候选 ID 哈希，排除全部 1,680 张照片。剩余照片的 ID 加上固定前缀 `retinex-ppocr-calibrated-holdout-v1:` 后按 SHA-256 排序，取最前面的 240 张作为本轮候选。[TextOCR 数据](https://textvqa.org/textocr/dataset/) · [TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf) · [前一轮筛查记录](../../ppocr-character/holdout/selection.json)

沿用前一轮的文字框几何和标签资格规则。每张照片选择灰度中位数最低的合格文字框，候选按选区灰度中位数依次筛查，直到选满 96 张。筛查逐张比较前七轮候选照片和本轮已经选出的照片，若解码后的 RGB 像素相同，或感知哈希的汉明距离不超过 8，则跳过。筛选只用原始照片和官方标注，在定稿测试规则与运行留出集 OCR 之前冻结。数据没有现场照度或拍摄时间标注。[留出清单](manifest.csv) · [候选池、筛查记录与校验值](selection.json)

冻结清单列出照片及标注 ID、文字框坐标、亮度和校验值。原始照片与官方标注保存在本地缓存中。从项目根目录运行下列命令可重建清单及筛查记录，缓存齐备后可以离线重放。

240 张候选中有 213 张包含合格文字框。96 个入选文字框的灰度中位数范围为 0 至 0.2636，样本中位数为 0.1204。入选照片与筛查照片之间的最小感知哈希汉明距离为 12。使用本地缓存并拦截所有下载请求复跑后，清单和筛查记录逐字节一致。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_ppocr_calibrated_holdout.py --output .\results\ppocr-calibrated-replay\holdout\manifest.csv
```

[留出准备代码](../../../prepare_ppocr_calibrated_holdout.py)
