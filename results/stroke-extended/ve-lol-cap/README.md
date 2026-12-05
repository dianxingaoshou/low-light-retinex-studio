# VE-LOL-L CapFull 数据来源核对

从作者数据页链接的 VE-LOL-L ZIP 提取 CapFull 指定测试目录的低照与正常曝光图像。两边按编号 00690–00789 组成 100 对，正常参照去重后为 43 个文件。压缩数据按 ZIP 成员 CRC 和解包长度校验，再为图像记录 SHA-256。[官方数据页](https://flyywh.github.io/IJCV2021LowLight_VELOL/) · [IJCV 2021 论文](https://doi.org/10.1007/s11263-020-01418-8) · [官方测试清单](test.csv)

将两侧文件哈希成对核对后，这 100 对与本项目下载的 LOL-v2 Real 测试镜像逐对字节相同。结果只在 LOL-v2 Real 下计入一次。另将 43 个参照组与项目的历史感知哈希核对，40 组有相同指纹。在已有的 LOL-v1 `our485/low` 缓存中以相同编号比对，100 张中有 86 张可找到且原 PNG 字节相同。[跨来源配对核验](cross_dataset_audit.json) · [参照图核验](reference_audit.csv) · [LOL-v2 Real 实测](../lolv2-real/README.md)

在仓库根目录运行以下命令。脚本从官方 ZIP 下载包含测试图的两个区段与目录信息，共约 77 MB。若服务器不支持分段，可传入 `--archive` 指定已下载的约 1.84 GB 完整 ZIP。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_stroke_extended_pairs.py --compare-lolv2 .\results\stroke-extended\lolv2-real\test.csv
```
