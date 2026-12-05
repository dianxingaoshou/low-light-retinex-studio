# 实拍文字独立留出集

使用 TextOCR v0.1 官方验证分区的实拍照片和作者转录。重建此前两轮的候选排序，排除两次各 240 张候选照片。对剩余照片的 ID 按新的固定前缀做 SHA-256 排序，取前 240 张候选。沿用项目已有的文字框几何和字符筛选规则，每张照片只取输入亮度中位数最低的合格文字框。按输入亮度升序选出 96 张照片。选图只依赖原图、候选 ID 和作者标注，冻结前未运行增强和 OCR。[TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) · [官方验证集说明](https://textvqa.org/textocr/dataset/)

入选照片逐张与两轮的 480 张旧候选和已入选照片做解码 RGB 精确去重，并排除感知哈希汉明距离不超过 8 位的近重复。参照是官方文字转录。数据包含实拍照片中的局部暗部和阴影，拍摄时间与现场照度未标注。照片与标注随源数据独立获取，报告中保存样本指纹与裁切坐标。[冻结清单](manifest.csv) · [来源和选择参数](selection.json) · [上一轮独立留出协议](../../stroke-gated/holdout/README.md)

240 张新候选均已取得原图。211 张有合格文字框，选出的 96 张各有不同的解码 RGB 指纹。入选照片与更早候选及入选照片之间的最小感知哈希汉明距离为 12。各选区的灰度中位数介于 0.0070 和 0.2558 之间，96 个中位数的总体中位数为 0.1375。

在项目根目录运行下列命令。会从官方来源补齐临时目录中的照片和标注。之后评测可在本机离线运行。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_roi_stroke_holdout.py --output .\results\stroke-roi-replay\holdout\manifest.csv
```

[准备脚本](../../../prepare_roi_stroke_holdout.py)
