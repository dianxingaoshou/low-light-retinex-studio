# 低置信识读补救的实拍留出集

使用 TextOCR v0.1 官方验证分区的实拍照片与人工转录。按三轮原有的固定前缀逐轮重建候选排序，排除当时所有 720 张候选照片。对剩余照片按新的固定前缀做 SHA-256 排序，取前 240 张候选。沿用项目已有的文字框几何及字符资格规则，每张照片取输入灰度中位数最低的合格文字框。按选区输入灰度中位数升序筛入 96 张。样本选择只依据输入像素、照片 ID 和作者标注。冻结前未运行增强和 OCR。[TextOCR 论文](https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html) · [官方验证分区说明](https://textvqa.org/textocr/dataset/) · [上一轮留出协议](../../stroke-roi/holdout/README.md)

逐张与前三轮 720 张候选和当前已入选样本比较解码 RGB 指纹，并排除感知哈希汉明距离不超过 8 位的样本。评价目标为真实照片中的低亮度文字选区，数据未记录拍摄时间和现场照度。照片及转录保存在本机临时目录，公开清单包含照片 ID、冻结坐标及校验值。[冻结清单](manifest.csv) · [数据来源和筛选记录](selection.json)

240 张新候选均已取得原图，211 张有合格文字框。入选的 96 张具有不同的解码 RGB 指纹，和所有受检旧图及此前已选图的最小感知哈希距离为 12 位。入选文字框的输入灰度中位数范围是 0.0036–0.2431，样本中位数是 0.1264。从已下载的原图与官方标注重放后，清单及选择记录逐字节一致。

在项目根目录执行。准备脚本从作者公开来源补全照片与标注，之后可在本机离线评测。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_text_rescue_holdout.py --output .\results\text-rescue-replay\holdout\manifest.csv
```

[留出集准备脚本](../../../prepare_text_rescue_holdout.py)
