# MILL-s 官方实拍数据与清单

使用 MILL-s 的两个官方设备分组。DSLR 是 Nikon D5200，smartphone 是 Samsung Galaxy S7。作者固定相机的 ISO、快门等设置，在同一场景内逐级改变灯光，分别采集由暗到亮的 10 个输入档位和最高照度参照。这里按作者的档位编号记录，Level 1 最暗，Level 10 最亮，参照对应最高照度。两组均使用作者发布的 600 × 400 sRGB PNG。[论文及采集方法](https://arxiv.org/html/2511.15496v2#S4) · [作者仓库](https://github.com/CVC-Color/MILL#mill-dataset)

## 固定测试范围

选取官方测试目录的全部 8 个实物场景，编号 Test13 至 Test20。同一编号在两台设备上拍摄，使用同一设备、同一场景的最高照度帧作为参照。Nikon 的 Test13 Level 9 已由原作者因损坏移除，保留这一缺失项。因此正式测试合计 159 张低照输入，DSLR 79 张，smartphone 80 张。另有 16 张参照帧。跨照度统计应把同一场景的照度档位视作相关观测。[作者缺失帧说明](https://github.com/CVC-Color/MILL#mill-dataset) · [冻结测试清单](test.csv)

脚本也可提取官方训练和验证目录。训练 30 个场景，验证 12 个场景。为降低学习实验的数据量，固定使用各场景 Level 1、3、5、7、10 及对应参照。训练、验证和测试分别由作者目录确定。[冻结训练清单](train.csv) · [冻结验证清单](val.csv)

## 获取与核验

两份 ZIP 从作者发布的 Hugging Face 修订 `761a8e0320fa8e818e5929e0cba269015cd60e06` 下载。脚本核验完整 ZIP 的 SHA-256，只提取所需图片，并验证解码尺寸、RGB 格式和每帧的 PNG SHA-256。压缩包总计约 422 MiB，默认写入系统临时目录。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-mill'
& $python .\prepare_mill.py --root $data
# 训练需要时，额外生成 train.csv 和 val.csv。
& $python .\prepare_mill.py --root $data --development
```

官方 ZIP SHA-256 如下。

| 压缩包 | SHA-256 |
| --- | --- |
| `MILLs-DSLR.zip` | `cf14eaf7ac287a30822fd626cba76b255f39e416b95bcc089e48c7aa91503112` |
| `MILLs-smartphone.zip` | `ec732f0d4c15fdcfca5abfc2588385a7d9050722625ffd357f7ce5e9a155db7f` |

数据由 Maria Pilligua、David Serrano-Lozano、Pai Peng、Ramon Baldrich、Michael S. Brown 和 Javier Vazquez-Corral 发布。作者数据卡将该影像数据集标为 MIT。项目附带的照片对比图来自这些输入和参照帧，经过算法处理、裁切或拼版。完整原始影像可用脚本从作者处获取。[固定修订及许可](https://huggingface.co/datasets/davidserra9/MILL/blob/761a8e0320fa8e818e5929e0cba269015cd60e06/README.md) · [作者发布的影像归档及校验信息](https://huggingface.co/api/datasets/davidserra9/MILL/tree/761a8e0320fa8e818e5929e0cba269015cd60e06)
