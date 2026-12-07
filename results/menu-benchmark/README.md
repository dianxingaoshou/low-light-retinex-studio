# 17 种菜单算法的三组实拍配对评测

评测覆盖 RELLISUR 的 24 对、LSRW 的 48 对和 MILL-s 的 159 对，共 231 对、68 个场景分组。三个数据源分别汇总。MILL-s 的多档照度和不同设备在同一布置内归为一组，避免重复拍摄被当作独立场景。LSRW 和 MILL-s 已用于项目此前的模块验证，本轮检验当前默认配置在同一批样本上的表现。算法与模型权重对应项目提交 `c15321f`，计时设备为 AMD Ryzen 7 9700X。 [RELLISUR 选样说明](../external-scenes/README.md) · [LSRW 查重与对齐检查](../local-relight/data/README.md) · [MILL-s 设备与照度](../mill/data/README.md)

| 文件 | 内容 |
| --- | --- |
| [per_image.csv](per_image.csv) | 逐图逐算法的指标，以及对应场景、设备、照度和参考路径。 |
| [summary.csv](summary.csv) | 按数据源和设备汇总的画质、曝光计数和 CPU 核心耗时，`all` 表示该数据源的合计。 |
| [paired.csv](paired.csv) | Auto 相对自适应 Retinex 优化版和手动选择性补光与白平衡版的配对差。先在场景内求均值，再等权重采样场景。 |
| [timing.csv](timing.csv) | 固定 16 个样本的核心耗时，每条记录为同图同算法三次计时的中位数。 |
| [run.json](run.json) | 清单哈希、各算法默认参数、版本、计时设置和 Bootstrap 参数。 |

## 复现

在 Windows 的仓库根目录运行，沿用项目虚拟环境。准备脚本将源图存入本机临时目录。已准备好三份数据时直接运行最后一条命令，输出使用尚未创建的目录。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\prepare_rellisur_examples.py
& $python .\prepare_local_relight_test.py --root (Join-Path $env:TEMP 'retinex-local-relight-test')
& $python .\prepare_mill.py --root (Join-Path $env:TEMP 'retinex-mill')
& $python .\benchmark_menu.py --workers 4 --timing-groups 4 --output .\results\menu-benchmark-replay
```

评测先校验冻结清单中的图像哈希，再按同一解码和量化流程评分。并行画质评测结束后开始串行计时。报告的 RGB PSNR 与 MILL-s 历史对照中的亮度 PSNR 采用不同计算通道，分别解读。 [评测代码](../../benchmark_menu.py) · [历史 MILL-s 对照](../default-mill/README.md)

项目此前审核 LOL-v2-Real 时，发现其与训练用的 LOL-v1 开发图像有像素级重叠，因此完整 LOL-v2-Real 测试集未纳入本轮计数。 [重叠审核](../stroke-extended/lolv2-real/README.md)
