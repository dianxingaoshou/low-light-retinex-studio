# ESTR 实拍夜间词图与冻结清单

本次使用 Fu 等发布的 **ESTR 全部 60 张实拍夜间词图**。它们来自另行拍摄的夜间街景，包含英语和西班牙语文字。此次下载的转录均为 ASCII 字符。实验以作者已裁切的词图作输入，`x` 和 `y` 固定为 0，宽高覆盖整个原图，`text` 保存官方转录。因此这里评估的是**指定文字区域识读**，全图定位文字需要另外验证。输入宽度为 33–514 像素，高度为 22–186 像素。原 PNG 虽为 RGBA，60 张图的透明通道全部为 255。[论文及数据说明](https://arxiv.org/html/2604.23685v1#S3.SS1) · [项目冻结清单](test.csv)

准备过程只读作者的 `test_real.jsonl` 和 `low_light_test_real.zip`，严格保留 `l001` 至 `l060` 的全部样本。项目以往使用的 MILL 和 Cambridge 选区与这批词图分开。作者同仓发布的 LSTR 是从正常照度文字图合成的低照数据，本轮未下载。官方 ESTR 没有配对的正常曝光参照，因此结果用字符错误率、整词准确率等识读指标解释。[作者数据卡固定修订](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/blob/619e3c1d3bb27135da785b77d3c414a946e37000/README.md)

## 复现

在项目根目录用 PowerShell 运行。默认把下载的 ZIP、转录和原始词图保存在临时目录。命令核验归档和标签的 SHA-256，逐个核对清单中的路径、尺寸和哈希，按官方顺序重建测试清单。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-estr'
& $python .\prepare_low_light_text.py --root $data
```

| 官方文件 | SHA-256 |
| --- | --- |
| `low_light_test_real.zip` | `d4865e1790d9d2d5786a736b34934334ef262b3cddebac0e134c363e9465f6b3` |
| `test_real.jsonl` | `5bfa06daeb2a4b4e7e1ec995103f518ef0a8a19e180462c29b286b0c9e4dc57b` |

数据作者为 Xuanshuo Fu、Lei Kang、Ernest Valveny、Dimosthenis Karatzas 和 Javier Vazquez-Corral。发布方的数据卡将含 ESTR 的数据集标为 MIT。原始图片可按上面的步骤从作者处获取。论文的识别器为 TrOCR，本项目使用独立的固定识别配置，结果不能直接与论文表中的数值作同协议比较。[作者数据卡与许可](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/blob/619e3c1d3bb27135da785b77d3c414a946e37000/README.md) · [准备代码](../../../prepare_low_light_text.py)
