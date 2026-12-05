# SVT 实拍暗部词图补充测试

使用 Street View Text 的测试词图。原始数据来自 Google Street View，包含商铺标牌等实拍文字，词图和人工转录来自公开固定镜像。旧开发样本取自 TextOCR、ESTR、LSTR。SVT 的每条记录是一个裁好的词，当前镜像没有原始全景照片的编号。[SVT 官方数据说明](https://tc11.cvc.uab.es/datasets/SVT_1) · [固定镜像](https://huggingface.co/datasets/Bekhouche/SVT_STR/tree/be1df69b7cbc16f0a4deefbd82ca3e4b89d339cb/data)

测试集有 647 个词图，均通过短边至少 6 像素和英文 OCR 计分条件。按原始像素的 sRGB 灰度中位数升序选前 64 个词图，相同亮度按数据表行号排序。与已选词图相同的 RGB 像素及感知哈希距离不超过 8 位的样本被跳过。入选词图的最低两两感知哈希距离为 14 位，灰度中位数介于 0.0364 和 0.1695。与项目已用的 ESTR 60 个、LSTR 128 个和 TextOCR 64 个词图对照，未发现完全相同的解码 RGB 像素。筛选不使用增强输出或 OCR 结果。[冻结清单](manifest.csv) · [选择记录](selection.json)

三种方案使用同样的词图输入、英文 Tesseract 和识读视图。词图中的低亮度只代表图像信号较暗，数据没有拍摄时段或照度标注。该实验用于补查实拍词图识读，主报告里的 TextOCR 留出实验更贴近日常整图增强后框选识读流程。SVT 的重采样区间以词图为单位，原场景重复关系未知。

## 实测结果

| 指标 | 关闭保护 | 旧版笔画保护 | 置信度门控 |
| --- | ---: | ---: | ---: |
| 仅识读增强图 CER | 36.77% | 38.72% | 36.21% |
| 仅识读增强图编辑数 / 359 字符 | 132 | 139 | 130 |
| 四视图 CER | 19.50% | 20.06% | 20.33% |
| 四视图编辑数 / 359 字符 | 70 | 72 | 73 |
| 四视图整词正确 / 64 | 42 | 41 | 43 |
| 单次增强平均耗时（ms） | 15.96 | 16.56 | 16.93 |
| 增强加四视图平均耗时（ms） | 402.15 | 407.09 | 403.79 |

门控相对旧方案在增强图单视图上少 9 次编辑，4 个词改善、4 个退步、56 个持平。CER 差为 −2.51 个百分点，95% 配对重采样区间为 [−8.43, +2.25]。四视图增加 1 次编辑，2 个词改善、2 个退步，其余 60 个持平。相对关闭方案，门控四视图增加 3 次编辑，CER 差为 +0.84 个百分点，区间为 [−0.56, +3.00]。[OCR 汇总](ocr_summary.csv) · [配对差值](ocr_paired.csv)

门控把词图上实际启用保护的像素比例从平均 28.56% 降到 5.68%。64 张词图均有部分像素启用，逐图核对确认零权重位置与关闭保护的结果逐像素相同。纯增强相对旧版平均增加 0.37 ms，四视图总耗时差的配对区间为 [−3.42%, +1.59%]。补充试验与主试验在同机不同的单线程进程运行，耗时应在各组配对内解读。[耗时汇总](runtime.csv) · [配对耗时](runtime_paired.csv) · [运行环境](run.json)

## 复现

PyArrow 仅用于读取固定测试档案，安装到临时目录后执行准备脚本即可。评测脚本直接读取已经校验的词图，不依赖 PyArrow。源图和转录留在本地数据缓存。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-stroke-svt'
$reader = Join-Path $env:TEMP 'retinex-stroke-svt-reader'
$manifest = '.\results\stroke-gated\svt\manifest.csv'
& $python -m pip install --target $reader --no-deps 'pyarrow==19.0.1'
$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = $reader
try {
    & $python .\prepare_stroke_svt.py --root $data --output .\results\stroke-gate-replay\svt
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
& $python .\benchmark_stroke_gate.py --root $data --manifest $manifest --labels (Join-Path $data 'labels.csv') --output .\results\stroke-gate-replay\svt --max-edge 800
```

[固定 OCR 安装](../../mill-ocr/README.md#复现)
