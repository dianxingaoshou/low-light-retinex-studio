# 分歧字符校验的实拍留出集

本轮留出集取自 TextOCR v0.1 官方验证分区，每张实拍照片仅保留一个文字选区。按前六轮各自的固定排序前缀重建每轮 240 张候选，对照已发布的 ID 校验值，排除全部 1,440 张照片。将剩余照片的 ID 加固定前缀 `retinex-ppocr-character-holdout-v1:` 后计算 SHA-256，取排序最前的 240 张作为新候选。[TextOCR 数据](https://textvqa.org/textocr/dataset/) · [TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf) · [前一轮筛查记录](../../ppocr-guard/holdout/selection.json)

沿用前一轮的文字框几何和标签资格规则。每张图选择灰度中位数最低的合格文字框，再按灰度中位数依次筛查，直到选满 96 张。将每个候选与此前六轮的 1,440 张候选、以及本轮已经入选的照片比较解码 RGB 像素指纹和感知哈希。解码像素相同或感知哈希汉明距离不超过 8 就跳过。选图依据是原始照片和官方标注，准备过程未运行增强或 OCR。实拍照片没有现场照度或拍摄时间标注。[留出清单](manifest.csv) · [候选池、筛查记录与校验值](selection.json)

240 张新候选中，209 张有合格文字框。96 个入选文字框的归一化灰度中位数在 0.0035 至 0.2656 之间，样本中位数为 0.1349。所有入选照片与筛查照片的最小感知哈希汉明距离为 12。用本地缓存重放并阻断下载请求后，清单和筛查记录逐字节一致。

冻结清单列出照片及标注 ID、文字框坐标、亮度和校验值。下载过的照片和官方标注保存在本地缓存中。在项目根目录运行下列命令可重建清单和筛查记录。本地缓存齐备后可以离线重放。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_ppocr_character_holdout.py --output .\results\ppocr-character-replay\holdout\manifest.csv
```

[留出准备代码](../../../prepare_ppocr_character_holdout.py)
