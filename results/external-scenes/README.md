# 其他公开实拍数据集的补充测试

本轮固定运行项目的自适应 Retinex 和当前桌面默认 Auto，使用此前未纳入项目训练和调参的三份公开实拍数据。样本按原文件、拍摄条件和原图亮度预先选定，对比图的展示位置也在计算增强结果之前固定。

| 来源 | 冻结测试输入 | 观察目的 | 源图和图版许可 |
| --- | --- | --- | --- |
| RELLISUR 官方 Test | 从含两档曝光和 ×1 参照的 84 个测试序列中，按编号排序后分成 12 段并取段中心。每序列固定 −3.0 EV 和 −4.5 EV，共 24 对。 | 短曝光下的亮度和细节恢复。低照和正常曝光均使用作者发布的 ×1 版，统一比较 625 × 625 的 RGB。 | 成品图版按原始归档内的 CC BY-NC-SA 条款发布，署名 Aakerberg、Nasrollahi 和 Moeslund。 [论文](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/7ef605fc8dba5425d6965fbd4c8fbe1f-Paper-round2.pdf) · [原始归档](https://zenodo.org/records/5234969) |
| Night-haze 原系列 | 两个布置、4 档作者命名的灯光，无雾和 `hazy-2` 各一张，共 16 张。展示选同一较弱灯光档 `light-3` 的两布置、两雾态。 | 观察弱光与雾散射共同存在时的暗部和光晕。无雾照片是去雾数据中的条件对照，当前增强测试按无配对正常曝光参照处理。 | CC BY 4.0。署名 Filin、Kopylov、Seredin 和 Gracheva。 [作者数据与许可](https://data.mendeley.com/datasets/jjpcj7fy6t/1) · [采集论文](https://doi.org/10.22323/1.429.0019) |
| MIT Multi-Illumination 官方 JPEG 测试集 | 从 Everett 测试目录按房型抽取 12 个室内视角，每视角从 25 个反射闪光照明方向中选输入平均亮度最低的一张。 | 观察暗角、局部反射和混合亮暗下的增强行为。不同光向对应不同光照分布，同一输入按无配对正常曝光参照处理。 | 作者数据页标记 CC-BY。署名 Murmann、Gharbi、Aittala 和 Durand。图中的灰球与镜面球是作者的采集探针。 [数据与许可](https://projects.csail.mit.edu/illumination/) · [ICCV 原文](https://openaccess.thecvf.com/content_ICCV_2019/html/Murmann_A_Dataset_of_Multi-Illumination_Images_in_the_Wild_ICCV_2019_paper.html) |

Rellisur 的项目页和归档条目元数据写有 CC BY 4.0，数据包内的 `LICENSE.txt` 明示非商业与同许可条件。这里按包内条款标注该数据的衍生拼图。三张图各自继承各自来源的许可，图中标注署名，PNG 元数据记录尺寸变换、算法处理和拼版。

## 评测方法

读取时应用 EXIF 方向校正，统一到 RGB8，长边超过 800 像素时用相同的 Lanczos 规则保持比例缩小。Night-haze 的原始 JPEG 为 6000 × 4000，本轮在 800 × 533 输入上运行。RELLISUR 输入及参照在原尺度上成对比较。两种方法均使用冻结代码的默认参数。对比图统一缩略显示。

配对组以实际输出 RGB8 计算 RGB PSNR、RGB SSIM 与平均像素 ΔE76。两组无正常曝光参照的照片记录输出平均亮度，以及输入亮度低于 0.20 的像素平均提升量，用于描述调整行为。另记录输入亮度至少 0.70 时的平均绝对改变量，以及输出新增进入亮度 0.98 以上的像素比例。这些诊断量使用编码 RGB 的 Rec.709 加权亮度。局部灯光、反射探针和雾层都可能影响临近白色区域的变化。

CPU 时延对应台式机的热态增强调用，记录每张图上三次轮换计时的中位数。计时范围为算法调用，源图读取、缩小、评分与生成图版在计时之外。

## 实测与展示

| RELLISUR 同尺度 24 对 | RGB PSNR（dB）↑ | RGB SSIM ↑ | ΔE76 ↓ | 过亮 / 过暗 |
| --- | ---: | ---: | ---: | ---: |
| 短曝光 | 8.43 | 0.1237 | 41.96 | 0 / 24 |
| 自适应 Retinex | 17.60 | 0.5381 | **19.15** | 1 / 16 |
| 默认 Auto | **18.43** | **0.5782** | 19.25 | 1 / 10 |

−3.0 EV 的 12 对照片上，Auto 相对自适应版的平均 RGB PSNR 为 19.22 → 19.29 dB。−4.5 EV 的 12 对上为 15.98 → 17.56 dB。24 张配对图中 Auto 的 PSNR 高于自适应版的有 19 张。以下四个预先选定的样例展示短曝光、两种实际增强输出以及同尺度正常曝光。第一行的瓶身标签场景是 PSNR 下降的反例，第二行的砖瓦和玻璃窗在较暗的输入中得到提亮。

![RELLISUR 四个冻结场景的短曝光、两种增强输出与实拍参照](figures/rellisur-comparison.png)

| 无正常曝光参照的场景 | 方法 | 平均输出亮度 | 输入暗区平均增亮 | 输入亮区平均绝对改变量 |
| --- | --- | ---: | ---: | ---: |
| Night-haze（16 张） | 自适应 Retinex | 0.437 | 0.192 | 0.0293 |
| Night-haze（16 张） | 默认 Auto | 0.406 | 0.189 | 0.0006 |
| MIT Multi-Illumination（12 张） | 自适应 Retinex | 0.381 | 0.168 | 0.0210 |
| MIT Multi-Illumination（12 张） | 默认 Auto | 0.368 | 0.183 | 0.0004 |

亮度值为 0–1 刻度。只对相应区域非空的帧统计区域指标。Night-haze 的暗区在 14 张中存在，亮区在 12 张中存在，MIT 样本的亮区和暗区均有 12 张。Night-haze 图版四行依次为第一个布置无雾、有雾和第二个布置无雾、有雾。每行可从原图、自适应版到 Auto 检查背景细节与灯晕。

![Night-haze 在同一较弱灯档的四组实拍增强图](figures/night-haze-comparison.png)

MIT 图版按餐区、厨房、起居室和大厅排列。画面中的镜面探针、玻璃柜和亮面保留局部高光，暗桌面和衣物受到补光。上述分组统计描述效果行为，视觉结果可对照实际样图。 [逐图输出指标](per_image.csv) · [分组汇总与耗时](summary.csv) · [运行记录](run.json)

![MIT 官方测试分区四种室内布置的方向照明实拍](figures/multilum-comparison.png)

## 复现

在项目根目录使用已准备的 Python 环境。三份下载脚本均校验冻结文件哈希。RELLISUR 脚本只请求归档所需的字节范围，Night-haze 脚本按文件下载，MIT 脚本获取作者公开的 JPEG 测试 ZIP 后只提取所选图像。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $python .\prepare_rellisur_examples.py
& $python .\prepare_night_haze_examples.py
& $python .\prepare_multilum_examples.py
& $python .\benchmark_external_scenes.py
```

原始文件准备在临时目录 `retinex-external-scenes`。报告随附冻结清单、逐图数值、汇总和有署名的实际比较图。 [RELLISUR 清单](rellisur.csv) · [Night-haze 清单](night-haze.csv) · [MIT 清单](multilum.csv) · [实验脚本](../../benchmark_external_scenes.py)
