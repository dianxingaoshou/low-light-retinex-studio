# 低照度照片中的文字辨读

## 项目背景与使用场景

手机在夜间或室内弱光下拍摄时，标牌、设备铭牌和包装文字可能埋在噪声里。先前的全图自动增强解决的是画面整体可见性。提亮以后，字旁的反光、压缩伪影和噪点也会更明显，去噪过强时细笔画还可能断开。项目先前在 MILL 和 Cambridge 上测到 OCR 改善随照度和场景变化，因此这次为**用户已框选的一行文字**单独设置处理与评价流程。[先前的固定 OCR 对照](../mill-ocr/README.md)

桌面端仍可用于查看完整照片。需要读标牌或编号时，在对比图框选一行，点击「识读选区」。系统从相同的原尺寸区域读取原图和当前增强图，在本机运行。结果窗口给出可复制的候选、候选来源图和各处理方式的识读结果。读法冲突、单一视图有结果或置信分数不足时显示「待核对」。当前验证集中在拉丁字母和数字。

## 来自前沿研究的启发

| 研究 | 本项目对应的设计 |
| --- | --- |
| Fu 等《Reading in the Dark》，ICPR 2026 | 将低照增强与 OCR 联合优化，并提出 ESTR 实拍词图。项目以 ESTR 测认字效果，固定 OCR，比较对同一原始选区做不同处理的结果。[Springer 正式论文](https://link.springer.com/chapter/10.1007/978-3-032-31452-9_9) |
| 《Text-Aware Image Restoration with Diffusion Models》，ICLR 2026 | 将文字特征引入扩散图像修复，说明文字细节需要专门约束。项目保留每个候选的像素证据，用局部背景归一化和笔画分离处理选区。[论文入口与作者实现](https://github.com/cvlab-kaist/TAIR) |
| Kim 等《Hallucination-aware evaluation and confidence-guided selective routing for hybrid VLM-OCR》，IJDAR 2026 | 将置信度、多模型调用成本和错误输出分别报告。项目按多视图证据提示核对，同时报告识读错误率、空结果、待核对比例和耗时。[论文](https://link.springer.com/article/10.1007/s10032-026-00620-7) |

## 局部处理与候选选择

1. **共享同一块原尺寸选区。** 四种视图采用相同的缩放和边框，分别来自原图、当前增强图、原图的局部对比度归一化、从局部视图得到的笔画与背景分离。
2. **保护弱信号。** 局部对比度处理中以邻域均值估计缓慢变化的背景，用带噪声下限的局部标准差约束增益。在二值视图中根据边缘背景与区域亮度选择黑字或白字极性。原始视图始终可参与比较。
3. **固定识别器、保留各候选。** 同一个 Tesseract 英文模型以单行模式识读各视图。像素相同的视图只识别一次。排序使用逐词分数和非重复视图间的完整读法一致性，保留大小写及标点差异。界面显示实际 OCR 候选和对应图像，不在图上重绘文字。
4. **提示需人工核对的结果。** 一种处理得到的候选、分数低于 70 或与另一读法分数接近时标记「待核对」。识别器分数用于排序，多个视图仍可能读错同一个字符。

[局部图像处理](../../algorithms/text_views.py) · [OCR 与一致性策略](../../text_recognition.py) · [实拍评测入口](../../benchmark_text_recovery.py)

## 独立实拍测试

下表使用加入全图笔画保护前的自动增强（提交 `ba3c1a6`）。当前默认四视图流程可附加一个按需核对的保护候选。[当前选区方案和结果](../stroke-roi/README.md) · [历史全图笔画保护试验](../stroke-protection/README.md)

使用 ESTR 全部 **60 张夜间实拍词图、380 个规范化字符**。作者已经框出目标词，因此这组实验评价指定区域的识读能力。每种方法共用相同的 Tesseract 5.4.0、固定英文权重和裁片尺寸。CER 为编辑数除以参考总字符数，计分忽略大小写、空白和标点。空结果按删除计入。未用 ESTR 测试标签训练识别器或选择参数。[数据说明与许可](data/README.md) · [逐图结果](per_crop.csv) · [运行配置与校验值](run.json)

| 输入或选择策略 | 字符错误率 ↓ | 整词正确 ↑ | 空结果 ↓ |
| --- | ---: | ---: | ---: |
| 只识别原图 | 25.53% | 38/60 | 12 |
| 只识别自动增强图 | 20.79% | 41/60 | 10 |
| 只识别局部对比视图 | 26.05% | 38/60 | 13 |
| 只识别笔画分离视图 | 30.53% | 34/60 | 15 |
| 原图和增强图中取较高分 | 18.16% | 41/60 | 7 |
| 四种视图中取最高分 | **16.58%** | **42/60** | **3** |
| 四种视图加一致性提示 | **16.58%** | **42/60** | **3** |

四视图策略相对只用整图增强，CER 降低 **4.21 个百分点**，整词正确多 1 张，空识别少 7 张。两种新增的局部视图单独使用的平均效果较弱，与原图和增强图一起比较时可以补充其他视图读不出的字符。加入一致性提示后，60 张图的候选读法和四视图最高分一致。免提示的 40 张中，38 张整词正确；20 张待核对，仍包含 4 张整词正确。这个提示用于安排人工核对的优先顺序。

四视图在本次测得的平均耗时约 **0.42 秒/选区**，包括离线 OCR 进程、视图处理和自动增强。只识别自动增强图约 0.11 秒。桌面端在用户调用识读时用后台任务处理。样本是英、西语夜间街景词图，中文、低照视频、严重失焦和全图文字定位仍需各自评测。[全部方法汇总](summary.csv)

![固定展示 ESTR 前四个词的原图、自动增强、局部对比和笔画分离](fixed-examples.png)

拼图固定展示清单前四张。ESTR 由 Xuanshuo Fu、Lei Kang、Ernest Valveny、Dimosthenis Karatzas 和 Javier Vazquez-Corral 发布，作者数据卡标注 MIT。图中进行了相同几何尺寸的缩放、局部处理和拼版。[固定版本数据卡](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/blob/619e3c1d3bb27135da785b77d3c414a946e37000/README.md)

## 在桌面端使用与复现

1. 双击 `启动系统.bat`，导入照片并等待原始尺寸结果。
2. 在「结果对比」里框出一行文字，点击「识读选区」，核对后可复制候选。
3. 识读使用本机 Tesseract。已有上轮 OCR 环境时会自动找到它。其他电脑可把 Tesseract 加到 PATH，或用 `RETINEX_TESSERACT` 指定可执行文件、用 `RETINEX_TESSDATA` 指定权重目录。[固定版本安装与模型下载](../mill-ocr/README.md#复现)

```powershell
$python = '.\.venv\Scripts\python.exe'
$ocr = Join-Path $env:TEMP 'retinex-mill-ocr'
$env:OPENBLAS_NUM_THREADS = '1'
& $python .\prepare_low_light_text.py
& $python .\benchmark_text_recovery.py --tesseract "$ocr\tesseract\tesseract.exe" --tessdata "$ocr\tessdata-fast-fixed" --output .\results\text-recovery-replay --figure
```
