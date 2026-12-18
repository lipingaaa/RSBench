# RSBench 3.0

用于比较遥感基础模型嵌入、固定下游探针和应用模型的跨区域评测框架。完整版提供 45 个区域的 176,799 条评测记录、65 个源窗口、129 个 GIS 标签栅格及两套评测配置。

**[评测框架与打分手册（PDF）](评测框架与打分手册.pdf)** · [数据划分统计](data/summary.csv) · [默认协议](data/suite.json) · [专项榜配方](recipes/land.json) · [示例成绩单](examples/result/scores.csv)

## 快速开始

推荐 Python 3.13。在仓库根目录运行以下命令，或直接用浏览器打开本地的 `开始阅读.html`。

```bash
python -m pip install -r requirements.txt
python tools/check.py
python score.py examples/location run_demo --base examples/constant --track application
```

打开 `run_demo/index.html`。示例使用常数向量和地理坐标对照，候选总分约 31.32。此分数仅用于复现检查。每次运行请指定新的输出目录。GeoTIFF 采样与 GIS 导出另需 rasterio，已验证版本为 1.5.0。

## 正式评测

|任务|主指标|权重|
|---|---|---:|
|地物分类|Macro F1|20%|
|语义分割|mIoU|20%|
|语义检索|Top-1|10%|
|树冠损失识别|正类 F1|30%|
|地表高程回归|归一化 MAE 得分|20%|

用 `data/*_inputs.csv` 提取样本向量。每个版本单独放置五份 NPZ，每份包含字符串数组 `id` 和特征矩阵 `X`。使用自有下游模型时提交对应测试集的 `id,pred` CSV。

```bash
python score.py V2 run_linear --base V1
python score.py V2 run_forest --base V1 --track forest
python score.py predictions_v2 run_app --base predictions_v1 --track application
```

自定义套件和版本登记见 [手册](评测框架与打分手册.pdf) 与 [实验登记模板](recipes/实验登记模板.md)。同一榜单要求相同协议、赛道、代码和环境。

## 数据和权限

本仓库含测试答案。对外评测请分发无标签输入表、训练验证表和空白提交模板，避免直接共享整个仓库。公开产品标签存在制图误差，结果仅代表指定样本上的产品复现能力。

数据来源为 [ESA WorldCover](https://esa-worldcover.org/en/data-access)、[Hansen GFC](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html) 和 [Copernicus DEM](https://doi.org/10.5270/ESA-c5d3d65)。源数据裁剪、重编码与抽样信息见 [数据来源](data/sources.csv) 和手册第 19 页。使用与分发时请遵循各数据源的许可及署名要求。
