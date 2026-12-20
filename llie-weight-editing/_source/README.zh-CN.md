# 低光增强的单次推理改权实验

[English](README.md) · [逐图分数](results/per_image.csv) · [输入清单](results/inputs.csv) · [指标与权重来源](PROTOCOL.md)

## 先核对论文数字

解压后在根目录运行以下命令。只需要 Python 3.10 或更高版本，无需安装其他依赖。

    python verify.py

脚本验证文件散列、9 个模型、7 个测试划分、236 张图片、6 种策略和全部 12,744 条记录。完整版还会核对 9 份权重差分档案中的输入与输出散列。数据集原图与第三方权重需自行从原项目获取。

三项主指标按数据集等权计算，方向统一后提高 3.281%。加入 CLIP-IQA 和 BRISQUE 后，五项平均提高 5.366%，去掉 BRISQUE 后四项平均提高 3.961%。七库分别汇总九个模型时五项均改善。细分到模型与数据集，五项同升为 24/63 组，逐图为 422/2,124 组。七库曾用于开发分析，不能当作盲测。

## 运行测试

    python -m pip install -r requirements.txt
    python demo.py
    python -m unittest discover -s tests -v
    python uncertainty.py

演示使用模拟的四帧特征，检查跨帧一致成分和随机波动，以及卷积核改动的幅度。统计脚本按照片配对重采样 10 万次，复核五类对照各五项指标的区间。

## 给新照片做增强

    python fetch_weights.py
    python run.py --weights weights/dceplus.pth --input photo.png --output outputs/edited.png
    python run.py --mode original --weights weights/dceplus.pth --input photo.png --output outputs/original.png

把 photo.png 换成实际图片路径。默认使用 CPU，GPU 可加 `--device cuda`。下载脚本只从原作者仓库获取指定版本的 Zero-DCE++，并校验权重。普通噪声分支支持 Zero-DCE++ 和 HVI-CIDNet 逐图计算，后者的接入方式见英文文档。两个实现都在参考 GPU 上重现了 236 张登记图像。高噪声分支需要另行标定，程序会明确报错。其余七个模型目前提供登记图片的权重差分回放。

## 对照登记图像

从完整版根目录运行，保留 edits 下各个模型的 ZIP 文件。核对 [原始模型散列](results/checkpoints.json) 和输入像素散列。使用 SCI 的示例如下。

    python run.py --mode replay --model SCI --weights weights/medium.pt --archive edits/SCI.zip --input inputs/lsrw/Huawei_2059.png --output outputs/sci.png --device cuda

回放从原权重加上指定输入的参数差分，推理后自动恢复。输出使用解码后的 RGB 像素做 SHA-256 核对。不同 GPU、算子和解码器可能造成差异。回放耗时包含读取档案，论文耗时来自原始在线计算。大模型参与离线方案设计，部署时没有大模型调用。标量消融能支持结构化改权有效，无法单独证明大模型设计优于人工设计。
