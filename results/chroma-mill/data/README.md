# CHROMA-MILL 彩色照明评测清单

CHROMA-MILL 在固定相机参数下，用四种校准光源拍摄同一静物场景。作者还在对齐的线性 RGB 图像上，以常量权重叠加不同照明条件的拍摄结果。其混合照明的颜色在空间上均匀，适合测量统一混色下的补光与白平衡。分区域色温变化需要另行评测。[论文及其数据限制](https://arxiv.org/html/2611.04092v1#S3) · [作者的线性叠加实现](https://github.com/CVC-Color/CHROMA-MILL/blob/bf607cec57739932ad2800501b1aa1601bfe4fe5/scripts/generate_combinations.py)

## 样本范围

| 子集 | 布置和照度 | 照明类别 |
| --- | --- | --- |
| 作者附带的 Test15 样例 | 1 个布置，Nikon 的 Level 2、5、10 和手机的 Level 5，共 24 张输入 | 16 张单光源实拍，8 张作者生成的线性混色 |
| 作者发布的验证集子集 | 手机的 Val1、Val3、Val5、Val7，各取 Level 2、8，共 48 张输入 | 32 张单光源实拍，16 张由本项目按作者叠加公式生成的线性混色 |

作者 GitHub 自带的测试样例使用 Test15 同一布置；两台设备和多个照度档增加了条件覆盖。作者 Hugging Face 固定修订的两个官方 test 目录共有 159 张可枚举低照输入，文件名均为白光，因此从公开 val 目录另固定取 4 个彩光布置。验证子集在查看增强结果之前按编号间隔选择，沿用作者的 val 划分，和 Test15 样例分别报告。与 MILL 对应的最亮白光实拍参考作 63 位感知哈希核验时，Test15 的 Nikon 和手机距离分别是 2 和 6，Val1、Val3、Val5、Val7 的手机距离分别是 4、0、2、4。CHROMA-MILL 在这些布置上提供新的照明条件，统计独立布置时两套数据不能相加。[作者附带测试样例](https://github.com/CVC-Color/CHROMA-MILL/tree/bf607cec57739932ad2800501b1aa1601bfe4fe5/samples) · [作者发布的固定数据版本](https://huggingface.co/datasets/priubrogent/CHROMA-MILL/tree/fcb84de6a849931cc7d1583ebcdce3ca2006d2fd)

## 参考帧与色度

主参考 `reference` 使用同设备、同布置的 **最高档白光**（Level 11），评价补光与白平衡的联合结果。`wb_reference` 使用 **同档白光**，用于单独诊断白平衡。`exposure_reference` 使用 **同色光源最高档**，用于单独诊断补光。在验证子集的混色条件下，最高档参照也按相同配方叠加。作者 Test15 附带样例只包含最高档白光，没有附带彩色最高档，因此彩光和混色情况的单项补光参考留空。[组合参考的发布说明](https://huggingface.co/datasets/priubrogent/CHROMA-MILL/blob/fcb84de6a849931cc7d1583ebcdce3ca2006d2fd/README.md) · [主参考映射](https://github.com/CVC-Color/CHROMA-MILL/blob/bf607cec57739932ad2800501b1aa1601bfe4fe5/test.py)

每行的 `illuminant_x` 和 `illuminant_y` 是光源 CIE 色度。四种实拍光源采用作者校准值，作者附带混色采用文件名标记。本项目的 Rg50 取红光与绿光各一半，Rgb33 取红光、绿光和蓝光各三分之一。混色 CIE xy 按作者给出的光源 CIE xy 和全功率亮度计算加权 XYZ 后归一化。这个值来自照明定义，与增强图的像素平均色度具有不同含义。[作者色度及全功率亮度常量](https://github.com/CVC-Color/CHROMA-MILL/blob/bf607cec57739932ad2800501b1aa1601bfe4fe5/chromamill/illuminants.py)

## 文件与复现

脚本从两个固定版本查验源文件。作者 GitHub 样例由 Git blob SHA-1 校验，Hugging Face 验证集原图由 LFS SHA-256 校验。对线性 RGB 做最多 600 像素长边的面积缩放，按标准 sRGB 曲线编码为 8 位 PNG 后交给桌面算法。补充混光使用源图的线性数值叠加，未在叠加与统一 sRGB 编码之间插入 8 位取整。清单同时记录导出的 PNG 字节与解码 RGB 的 SHA-256。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = Join-Path $env:TEMP 'retinex-chroma-mill'
& $python .\prepare_chroma_mill.py --root $data
```

[Test15 清单](test.csv) · [Test15 源文件](test-sources.csv) · [验证子集清单](validation.csv) · [验证子集源文件](validation-sources.csv) · [数据准备代码](../../../prepare_chroma_mill.py)

数据作者为 Pol Riubrogent-Comas、David Serrano-Lozano、Maria Pilligua、Michael S. Brown、Ramon Baldrich 和 Javier Vazquez-Corral。Hugging Face 数据卡标注 MIT。可再分发的示例拼图使用该数据卡覆盖的验证集来源，并注明缩放、sRGB 编码、混色或增强处理。[数据集许可标注](https://huggingface.co/datasets/priubrogent/CHROMA-MILL/blob/fcb84de6a849931cc7d1583ebcdce3ca2006d2fd/README.md)
