# PP-OCR 置信度路由的实拍留出集

使用 TextOCR v0.1 官方验证分区的实拍照片和人工转录。按原有固定前缀依次重建此前四轮各 240 张候选，并排除这 960 张照片。将剩余的照片 ID 按新固定前缀做 SHA-256 排序，取最前面的 240 张候选。沿用项目已有的文字框几何和标签资格规则，每张照片取灰度中位数最低的合格文字框，再按选区输入灰度中位数升序筛入 96 张。筛查与选图只使用原图、照片 ID 和作者标注，未运行增强或 OCR。[TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) · [官方验证分区说明](https://textvqa.org/textocr/dataset/) · [上一轮留出协议](../../text-rescue/holdout/README.md)

将每张入选图与此前四轮候选及当前已入选的照片比较解码 RGB 指纹和感知哈希，排除精确重复和感知哈希汉明距离不超过 8 的照片。文字区域可低亮或处于阴影，照片的拍摄时段和现场照度没有标注。公开清单包含照片 ID、冻结坐标和校验值，原图与文字转录保存在本机缓存。[冻结清单](manifest.csv) · [筛查与数据来源记录](selection.json)

240 张新候选图均已取得，208 张有合格文字框。96 个入选选区的输入灰度中位数范围为 0–0.2892，样本中位数为 0.1597。入选图与筛查中已比较照片的最小感知哈希汉明距离为 12。重建的旧候选 ID 校验值与历次报告一致，从本地缓存重放得到的清单及筛查记录逐字节相同。

从项目根目录执行数据准备脚本。原图和作者标注缓存就绪后，评测可以离线运行。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_ppocr_holdout.py --output .\results\ppocr-routing-replay\holdout\manifest.csv
```

[留出集准备脚本](../../../prepare_ppocr_holdout.py)
