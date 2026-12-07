# 基于自适应Retinex与轻量 CNN 的低照度图像增强及离线文字识读系统

**一张暗光照片该提亮多少？提亮后，哪些区域该多去噪，哪些细节该保留？** 这个课程项目围绕这两个问题实现了图像增强工作台。桌面端和命令行默认使用「自动增强」。系统用 Retinex 和轻量 CNN 按区域调节补光与去噪，并在可信色偏明显时调整白平衡。安装依赖后即可在 CPU 上离线处理，仓库附有训练好的权重。

**[提交验收与训练复现记录](results/submission-acceptance/README.md)** · **[课程项目完整报告](低照度图像增强与离线文字识读_课程项目报告.md)** · [仓库与最终提交包](#仓库与最终提交包) · [车库实拍识读案例](低照度图像增强与离线文字识读_课程项目报告.md#88-实拍应用案例) · [运行第一个样例](#快速上手) · [理解各算法版本](#算法流程与版本) · [查看实拍结果](#区域去噪的实拍结果) · [复现实验](#复现实验) · [项目设计方案](项目设计方案.md)

**离线文字选区补救。** 整图自动增强默认关闭笔画保护。选区以 Tesseract 为首轮，结果为空或置信度低于 70 时调用离线英文 PP-OCRv5 Mobile。桌面默认对两台识别器做分数校准，按单字符和多字符分歧分别采纳。在 96 张新实拍图上，CER 相对上一版从 13.32% 降至 12.01%，误替换保持 4 次，平均选区耗时从 323.35 ms 变为 323.22 ms。[默认规则与实拍评测](results/ppocr-calibrated/README.md) · [模型安装与初版评测](results/ppocr-routing/README.md)

**单字符分歧校验试验。** 用 Tesseract 不同视图的票数和 PP-OCR 在分歧字符上的置信度联合判断。在当轮 96 张实拍留出图上，两版各出现 1 次误替换，试验规则挡回 3 张有益修正，CER 从 18.01% 升至 18.57%，耗时基本持平。[规则、留出结果与复现](results/ppocr-character/README.md)

**非空替换校验试验。** 用 192 张实拍开发图定下双引擎分数和字符差异门槛，再在另外 96 张实拍图上与初版配对比较。两版均无误替换，校验版挡回 7 张有益修正，CER 从 15.56% 升至 17.17%，平均耗时基本一致。[试验规则、逐图数据和复现命令](results/ppocr-guard/README.md)

**扩展测试。** 延用同一版算法，补测更多实拍照明条件与文字图，并筛查公开测试集和历史开发图的重合。[扩展测试与复现](results/stroke-extended/README.md)

**夜间文字辨读。** 在对比图里框选一行标牌、铭牌或包装文字，点击「识读选区」。系统用原图、自动增强图和两种局部处理做离线识读，读法不一致时提示核对。[使用场景和 OCR 多视图消融](results/text-recovery/README.md)

**选择性补光与局部白平衡。** 新融合模式让暗区继续使用已有的 Retinex 与区域 CNN，让接近正常曝光的区域尽量保留输入。MILL 回归中过亮帧从 77 降到 62。报告含 48 对新留出实拍、CHROMA-MILL 混色消融和补光参与度图。[局部补光结果](results/local-relight/README.md) · [混光与白平衡结果](results/chroma-mill/README.md)

新增「自动融合 · 亮度色度分离去噪」。在 24 对本轮新留出的实拍图上，相对区域 CNN，对应平坦区的高频色差误差均值下降约 2.0%。自引导滤波也加入了逐元素等价的 CPU 加速。[论文调研、实测和复现](results/noise-split/README.md)

**MILL-s 跨照度评测。** 用两台设备拍摄的 8 个共同场景、159 张低照输入，对比区域 CNN、亮度色度分离与官方 Multinex-Nano，并加入固定 OCR。结果显示，分离版改善平均色差，而较亮输入的过曝仍是主要问题。另附基于 42 个研发场景的五折分组验证，以及曝光一致性原型在官方留出集上的消融。[实拍拼图、逐档曲线、OCR 和复现](results/mill/README.md)

**当前默认版的同批对照。** 在固定的 MILL-s 159 帧上重新运行默认自动增强、自适应 Retinex 和 Multinex-Nano，比较画质、曝光偏差、核心时延和 PNG 处理链路时延。随报告公开逐帧成绩、逐次计时和实际输出拼图。 [默认版对照与复现](results/default-mill/README.md)

**其他公开场景补测。** RELLISUR、Night-haze 和 MIT Multi-Illumination 共补充 52 张实拍输入。对比图分别展示同尺度短曝光恢复、弱光雾层与局部灯光，以及室内反射照明。 [三组数据的来源、实拍图与复现](results/external-scenes/README.md)

| 短曝光输入（1/250 秒） | 原自动融合的输出 | 同机位较长曝光参照（1/15 秒） |
| :---: | :---: | :---: |
| ![暗处的扶手椅和窗边人台只剩轮廓](results/unified/figures/window-input.png) | ![增强后红色椅面和人台可辨，窗外仍能看到树叶](results/unified/figures/window-adaptive_unified.png) | ![实拍参照中的室内墙面更亮](results/unified/figures/window-reference.png) |

观察窗边的红色扶手椅，增强后椅面已经可辨，后方墙面仍比实拍参照偏暗、偏绿。中图使用原自动融合 `adaptive_unified`。下文用另一组实拍照片对比三种方法对墙面彩噪的处理效果。这组室内照片由 Axel Jacobs 拍摄，示例做了缩放和增强，沿用 CC BY-SA 2.0。[短曝光原片](https://commons.wikimedia.org/wiki/File:HDRI_Sample_Scene_Window_-_03.jpg) · [较长曝光原片](https://commons.wikimedia.org/wiki/File:HDRI_Sample_Scene_Window_-_07.jpg) · [图片许可](https://creativecommons.org/licenses/by-sa/2.0/) · [更多室内与夜景对照](results/unified/README.md#实拍效果对比)

## 仓库与最终提交包

GitHub 提供在线查阅和源码复现入口。通过 `Code → Download ZIP` 可获取源码，首次启动按[源码版步骤](#快速上手)配置 Python 3.12 和依赖。课程最终提交 ZIP 解压后，可使用包内运行环境离线启动桌面、浏览报告和重训。下表的路径分别从仓库根目录和 ZIP 解压后 `先看这里.txt` 所在的目录开始。

| 内容 | GitHub 仓库 | 课程最终提交包 |
| --- | --- | --- |
| 算法与桌面平台 | [算法](algorithms/) · [界面](gui/) · [桌面入口](app.py) · [命令行](cli.py) · [指标](metrics/) · [测试](tests/) | `project/` 保存源码快照，主要子目录及脚本沿用仓库中的名称。 |
| 训练脚本和发布权重 | [曝光 CNN](train_exposure_cnn.py) · [区域去噪 CNN](train_regional_denoise.py) · [发布权重与曝光约束](algorithms/weights/) | 训练脚本位于 `project/`，桌面使用的发布权重位于 `project/algorithms/weights/`。 |
| 图像与训练清单 | [实拍演示图](report-assets/) · [LOL-v1 训练与验证划分](results/exposure-cnn/lol-train-val.csv) · [SICE、LSRW 配对清单](results/constrained-cnn/test.csv) · [LOL-v1 数据准备](prepare_exposure_data.py) · [历史配对数据准备](prepare_constrained_test.py) | `training/data/` 放齐两项模型使用的 533 对、1,066 张实拍训练与验证输入。`training/examples/` 放 6 对合成图，用于快速试跑训练。`training/` 也包含数据来源、校验值和训练工具。 |
| 报告、实验和验收 | [完整课程报告](低照度图像增强与离线文字识读_课程项目报告.md) · [实验记录](results/) · [验收截图与训练日志](results/submission-acceptance/README.md) | `project/项目报告.html` 可离线浏览。`project/report-assets/` 放图，`project/results/` 放实验记录。包根目录的 `验收说明.html` 链接到 `验收附件/` 中的截图、日志和权重校验记录。 |
| 启动方式与复现输出 | [源码版启动步骤](#快速上手) | `runtime/python/` 提供 Windows x64 运行环境，`runtime/ocr/` 提供英文 Tesseract 和 PP-OCR。包根目录可双击 `启动系统.bat`、`查看报告.bat` 或 `复现训练.bat`，训练结果写入 `training/outputs/`。 |

### 最终提交包中的训练图片怎么用

| 包内目录 | 图片及配对方式 |
| --- | --- |
| `training/data/LOLdataset/our485/low/` 和 `training/data/LOLdataset/our485/high/` | 各 485 张 LOL-v1 图，分别是低照输入和正常曝光参考。按同名配对，例如两个目录中的 `10.png`。 |
| `training/data/prepared/` | 48 对预处理图，包括 SICE 24 对、LSRW Huawei 和 Nikon 各 12 对。按前缀配对，例如 `Huawei-00102-low.png` 与 `Huawei-00102-reference.png`。SICE 参考沿用发布方选定的融合或 HDR 结果。 |
| `training/examples/low/` 和 `training/examples/high/` | 各 6 张合成图，按同名配对，`training/examples/split.csv` 记录划分。 |

曝光 CNN 使用 LOL-v1 的 403 对训练图和 82 对验证图。区域去噪 CNN 沿用该划分并加入 48 对预处理图，共使用 439 对训练图和 94 对验证图。区域训练加载包内固定的曝光 CNN，保持原实验的曝光条件。包内 `training/lol-image-sha256.csv` 记录 LOL-v1 图像哈希，`training/训练与数据说明.md` 与 `training/数据来源与使用说明.md` 记录数据来源及复现方法。

1. **查看单对图片。** 启动桌面后用「导入图像」选择低照图，再用「选择参考图…」载入同一对的参考图。原尺寸处理后可查看增强效果及 PSNR、SSIM。
2. **校验训练图片。** 双击 `training/训练工具.bat`，选择 `2` 按清单逐张核验。选择 `4` 可用 6 对合成图快速试跑一轮曝光 CNN。
3. **完整重训。** 双击包根目录的 `复现训练.bat`，或在训练工具中选择 `3`。系统校验图片后依次训练两个 CNN，新权重与训练报告写入独立的 `training/outputs/retrain-*/`，桌面端继续读取 `project/algorithms/weights/` 中的发布权重。

从 GitHub 获取源码后，可按各模型的复现说明准备对应数据并运行训练脚本。 [曝光 CNN 数据准备与训练](results/exposure-cnn/README.md#复现) · [区域去噪 CNN 复现训练](results/region-development/README.md#复现训练)

## 快速上手

**Windows 双击启动。** 在项目文件夹中双击 [启动系统.bat](启动系统.bat) 即可打开桌面工作台。启动器会复用项目目录中已有的 `.venv` 环境。如果是刚下载的项目，请先安装 Python 3.12（含 Windows 的 `py` 启动器）。首次启动会创建 `.venv` 并联网安装缺少的依赖，之后可以离线打开。

想在启动时载入上图的短曝光照片，也可以在 PowerShell 中执行以下命令。已有仓库的读者可直接在项目根目录从第三行开始。

```powershell
git clone https://github.com/dianxingaoshou/low-light-retinex-studio.git
cd low-light-retinex-studio
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\app.py .\results\unified\figures\window-input.png
```

**在桌面上处理。** 导入图像即运行「自动增强」。如果想让效果柔和些，调低「整体强度」，设为 0 可查看原图。需要比较时，可切换到「多算法」并选中手动方案。拖动框选同一块墙面或一行字即可同步放大，双击还原。「增益图」可查看各处的补光参与度及白平衡调整幅度，「去噪强度」显示平滑权重。

**用命令行跑同一张图。** 下面的命令默认自动增强，并用仓库自带的同尺寸实拍参照计算质量指标。

```powershell
$python = '.\.venv\Scripts\python.exe'
$sample = '.\results\unified\figures'
& $python .\cli.py "$sample\window-input.png" --reference "$sample\window-reference.png" --output .\results\demo
```

首次运行可在 `results/demo/window-input_auto/` 打开 `enhanced.png`，在 `metrics.csv` 查看指标，或用 `preset.json` 复用参数。`relight_weight.png` 显示补光参与度，`white_balance_shift.png` 显示实际白平衡修正。文件夹批处理会对每张照片独立估计。Python 接口 `enhance(image)` 仍默认使用 `adaptive`，可传入 `algorithm="auto"` 使用桌面的整图自动流程。

<details>
<summary>输入格式、指标和批处理</summary>

支持 PNG、JPEG、BMP、WebP、TIFF 和 GIF，多帧图取首帧。每张最多 1200 万像素，单边不超过 8192 像素。文件夹导入读取当前层。下例中的 `inputs` 和 `references` 替换为自己的目录，`preset.json` 来自桌面或 CLI 导出。

```powershell
& $python .\cli.py .\inputs --preset .\preset.json --reference .\references --output .\results\batch
```

PSNR 和 SSIM 需要同尺寸、内容对齐的正常曝光参照。没有参照时，可查看输入与输出间的亮度顺序误差（LOE）和输出的无参考质量指标 NIQE。NIQE 需要至少两个有效的 96 × 96 图块。批处理按文件名匹配参照并写出 `summary.csv`。

</details>

## 算法流程与版本

1. **估计光照和噪声。** 从亮度与色差通道的局部变化估计噪声，用多尺度引导滤波获得光照图。这样可以分别处理暗墙上的亮度波动、彩色斑点和物体边界。
2. **确定提亮幅度。** 自适应 Retinex 根据中间调与阴影两个亮度锚点计算基础增益，对混合光照场景局部补光。融合版进一步在最多 12 × 16 的网格上用轻量 CNN 预测曝光修正，曝光规则限制整图亮度和局部高光。
3. **分配去噪强度。** 原自动融合用最终增益估计噪声被放大多少。两个区域版本都沿用该曝光结果。局部规则根据平坦度、增益和噪声调节平滑。区域 CNN 复用曝光网络的 8 个隐藏特征，结合 7 个局部测量值，用新增的 205 个参数预测各格的去噪强度。
4. **恢复细节与颜色。** 区域控制图按输入亮度引导放大。算法分开处理亮度与色度，再用原曝光增益重建 RGB，对超出色域的颜色收缩色差。选区识读的置信度路由与整图增强共用同一个 CPU 工作台。[选区识读路由](text_recognition.py)

| 桌面菜单 | CLI 算法名 | 适合观察的问题 |
| --- | --- | --- |
| 自动增强（桌面和 CLI 默认） | `auto` | 按画面调整补光、去噪和白平衡，只需一个整体强度。 |
| 自适应 Retinex · 优化版 | `adaptive` | 仅用光照、曝光和噪声估计，能恢复多少暗部？ |
| 自适应 Retinex · 自动融合 | `adaptive_unified` | 由规则约束的曝光 CNN 如何改变补光，并影响后续去噪？ |
| 自动融合 · 区域规则去噪 | `unified_local_rule` | 固定融合版曝光后，用手工规则分区平滑有多少收益？ |
| 自动融合 · 区域 CNN 去噪 | `unified_local_cnn` | 在相同曝光下，从实拍配对图学习去噪强度能否进一步保护细节？ |
| 自动融合 · 亮度色度分离去噪 | `unified_split_chroma` | 保持区域 CNN 的曝光和亮度去噪，用独立的局部彩噪证据调整色度。 |
| 自动融合 · 选择性补光与白平衡 | `unified_local_relight` | 让已有融合保留暗区增强，并减少正常曝光部分的改动；白平衡可单独调节。 |

各区域版都含原有的 **1,637 参数曝光 CNN**。把「区域调节强度」设为 0 可逐像素恢复原自动融合。平台也保留了初版 `proposed`、三个曝光对照 `exposure_rule`、`exposure_cnn`、`constrained_cnn`，以及 HE、CLAHE、Gamma、SSR、MSR、MSRCR 六种基线。[算法注册与默认参数](algorithms/registry.py) · [曝光约束](algorithms/exposure_correction.py) · [自动融合](algorithms/fusion.py) · [区域去噪](algorithms/regional_denoise.py)

## 区域去噪的实拍结果

区域头使用 **439 对训练图、94 对开发验证图**。训练时固定曝光，对同一画面实际渲染五档去噪强度，用正常曝光参照评价色差、边缘和颜色，再生成各网格的学习目标。在 94 对验证图上，把每张图的 CNN 预测取均值、整图使用同一控制值，SSIM 为 0.7427。保留网格间的差异时为 0.7464。[训练方法与消融](results/region-development/README.md)

最终评测另取 **28 对未参与本轮训练和调参的实拍图**，包括 LSRW Huawei、Nikon 各 12 对，以及 Cambridge Canon 室内静物 4 对。先固定测试清单和选区，再运行三种方法。三者的最终曝光增益逐像素相同，因此这次比较可以单独观察去噪差异。整图指标覆盖 28 对，37 个预先选定的局部区域来自其中 25 个场景。

| 指标（按场景平均） | 样本 | 原自动融合 | 局部规则 | 区域 CNN |
| --- | ---: | ---: | ---: | ---: |
| 墙面高频彩噪误差 ↓ | 9 个场景 | 1.764 | 1.449 | **1.183** |
| 其他平坦物体彩噪误差 ↓ | 5 个场景 | 0.898 | **0.893** | 0.910 |
| 文字边缘误差 ↓ | 10 个场景 | 16.047 | 16.414 | **16.011** |
| 纹理边缘误差 ↓ | 13 个场景 | 11.216 | 11.480 | **10.756** |
| 整图 PSNR（dB）↑ | 28 对 | 17.733 | **17.773** | 17.720 |
| 整图 SSIM ↑ | 28 对 | 0.6776 | 0.6827 | **0.6905** |
| CPU 耗时（ms/张）↓ | 28 对 | **184.82** | 193.42 | 193.30 |

相对原自动融合，区域 CNN 在 **8/9 个墙面**上降低彩噪误差，平均降幅为 **32.9%**。在 **10/13 个纹理选区**上降低边缘误差，平均降幅为 **4.1%**。文字只有 5/10 改善，无法据此断言细字更易读。整图 SSIM 在 25/28 张上提高，平均 PSNR 略降。相对局部规则，CNN 的平均 SSIM 更高，两者每张耗时相差约 0.1 ms。在其他平坦物体上，规则版的平均彩噪误差更低。

下图每一格都是同一块墙面。**上排**依次为原融合、局部规则和区域 CNN，可比较墙中央细碎的红绿色斑点。**下排**依次为短曝光输入、较长曝光参照和 CNN 的实际调节图。

![同一墙面在三种方法下的局部放大，下排给出输入、参照和实际去噪调节](results/region-denoise/figures/Cambridge-01-wall-1.png)

照片来自 Kanita Karaduzovic-Hadziabdic、Jasminka Hasic Telalovic 和 Rafal K. Mantiuk 的实拍曝光序列，经缩放、裁切、增强和拼图。© 2016 Kanita Karaduzovic-Hadziabdic，CC BY 4.0。[原始数据与许可](https://doi.org/10.17863/CAM.6881) · [同场景书名放大图](results/region-denoise/figures/Cambridge-01-text-2.png) · [藤篮纹理放大图](results/region-denoise/figures/Cambridge-04-texture-2.png)

**如何解读。** PSNR 和 SSIM 衡量与参考帧的整图接近程度。局部误差是本项目为墙面色斑、文字和纹理设计的诊断指标，细小错位也会影响结果。耗时在 AMD Ryzen 7 9700X 上测得，图像长边 800 像素，预热后轮换顺序运行三次，每张取中位数，计入增强计算，读取和评测另计。这些数据支持上述采集组和尺度内的结论。对其他设备、运动场景和原生高分辨率的效果仍需单独验证。[完整报告与配对区间](results/region-denoise/README.md) · [选样与配准限制](results/region-denoise/DATA.md) · [逐图成绩](results/region-denoise/per_image.csv) · [逐区成绩](results/region-denoise/per_region.csv)

## 此前各阶段验证了什么

| 阶段 | 对照和结果 |
| --- | --- |
| 初版 → 自适应 Retinex | LOL-v1 eval15 的 15 对实拍图上，平均 PSNR 从 14.11 升至 17.11 dB，SSIM 从 0.5512 升至 0.7564。另测了模拟极暗、高噪、明暗混合及原曝光保真。[实拍逐图结果](results/retinex-v2/lol-v1.csv) · [模拟控制组](results/retinex-v2/simulated.csv) |
| 规则曝光与原始 CNN | LSRW 50 对实拍中，以输出平均亮度高于参考超过 0.05（0–1 刻度）为过亮，默认 Retinex、仅改规则、原始 CNN 分别有 4、1、9 张过亮。这促成了下一版的曝光约束。[三方案报告](results/exposure-cnn/README.md) |
| 给曝光 CNN 加入规则约束 | 48 对实拍中过亮从原 CNN 的 7 张降至 5 张，与规则版持平。相对规则版，SSIM 从 0.6370 提高至 0.6514。[约束 CNN 报告](results/constrained-cnn/README.md) |
| 将曝光、去噪与颜色恢复融合 | 另取 47 对实拍。相对上一版约束 CNN，平均 PSNR 从 16.347 升至 16.602 dB，过暗从 34 张降至 32 张，两者均有 3 张过亮。SSIM 的变化因设备组而异。[融合报告与图例](results/unified/README.md) · [在线运行三个实拍样例](https://colab.research.google.com/github/dianxingaoshou/low-light-retinex-studio/blob/main/results/unified/view_test_examples.ipynb) |

各行对应当时的算法和评测清单。早期的 48 对约束 CNN 测试图后来用于开发区域去噪头，最新区域版的留出结论取自上面的 28 对。

## 复现实验

在项目根目录执行下列 PowerShell 命令。数据准备脚本会联网获取这 28 对所需的实拍帧，核对文件与解码像素的校验值。评测脚本会按冻结选区计算指标，将逐图、逐区、耗时和配对统计写入单独的 `results/region-replay/`。训练好的权重随仓库提供，可以直接复评。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$data = Join-Path $env:TEMP 'retinex-region-test'
& $python .\prepare_region_test.py --root $data
& $python .\benchmark_regional_denoise.py --data-root $data --manifest $data --output .\results\region-replay
```

[冻结测试清单](results/region-denoise/test.csv) · [局部选区坐标](results/region-denoise/rois.csv) · [已发布的分组汇总](results/region-denoise/summary.csv) · [运行环境与校验值](results/region-denoise/run.json) · [从头训练区域 CNN](results/region-development/README.md#复现训练)

## 代码入口

| 想了解的部分 | 从这里开始 |
| --- | --- |
| 桌面、命令行与结果导出 | [桌面入口](app.py) · [桌面界面](gui/main_window.py) · [CLI](cli.py) · [共用处理与导出](processing.py) |
| 算法调用与实现 | [统一入口 `enhance(image, algorithm, params)`](algorithms/registry.py) · [自适应 Retinex](algorithms/adaptive.py) · [模型权重](algorithms/weights/) |
| 训练与评测 | [曝光 CNN 训练](train_exposure_cnn.py) · [区域 CNN 训练](train_regional_denoise.py) · [初版与优化版评测](benchmark_retinex.py) · [三方案评测](benchmark_regional_denoise.py) · [区域去噪回归测试](tests/test_regional_denoise.py) |
| 质量指标 | [PSNR 与 SSIM](metrics/psnr_ssim.py) · [LOE](metrics/loe.py) · [NIQE](metrics/niqe.py) · [NIQE 模型来源与许可](metrics/NIQE-NOTICE.txt) |

