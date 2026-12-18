# RSBench 4.0 · 遥感地理嵌入评测

**模型榜回答「相同影像交给不同编码器，谁提取的表征更有用？」**

**数据集榜回答「拿到一份现成的向量产品，在哪些地区能用，实际表现如何？」**

两张榜共用 2021 年的公开参考标签与空间划分，各自比较版本。当前聚焦地物识别、局部空间细节和跨区语义检索。

[评测手册 PDF](docs/RSBench-4.0.pdf) · [模型接入](#a-评测遥感地理嵌入大模型) · [数据集接入](#b-评测嵌入向量数据集) · [模型示例](examples/model/scores.csv) · [产品质量示例](examples/dataset/quality.csv)

![模型和数据集分别接入，共用三个固定测试，分别排名](docs/architecture.svg)

## 先选评测对象

| | A · 遥感地理嵌入大模型 | B · 嵌入向量数据集 |
|---|---|---|
|评测单位|冻结的模型权重及推理方法|一个已发布或已生产的向量版本|
|输入|自行提供同源影像与编码器，或受控提取的向量|年度多波段 GeoTIFF 或预提取向量|
|固定条件|影像、时窗、网格、预处理、评测样本与探针|目标年份、样本位置、标签与探针|
|关键检查|相同输入约定，全部样本有有效向量|测试覆盖率、缺测区域、非有限值、零向量和重复情况|
|能否归因于编码器|控制变量且确认输入一致后才可尝试|反映整个产品，包括数据源、尺度和加工过程|

若手里只有现成的年度向量产品，请选 **B**。本版固定下游读出方式，防止不同下游小模型和调参预算混入主分。两榜不混排，4.0 分数不与 3.x 横比。

## 先跑一遍示例

推荐 Python 3.13，在仓库根目录运行。示例只用本地数据，生成目录需为新路径。

```bash
python -m pip install -r requirements.txt
python tools/demo.py run_demo
python score.py run_demo/location run_model --base run_demo/constant
python score.py run_demo/gap run_dataset --base run_demo/complete
```

打开两个结果目录的 `index.html`。示例没有使用真实遥感模型，专门检验评分逻辑。

- **模型流程**使用常数和位置向量作对照，约 13.02 → 17.12 分。检索下降 7.16 分，触发复核。
- **数据集流程**只将同一位置向量在大阪的测试记录设为缺测，约 17.12 → 15.54 分。[区域报告](examples/dataset/regions.csv) 可定位覆盖缺口。

## A 评测遥感地理嵌入大模型

1. 复制 [模型登记示例](recipes/model.json)，修改名称、版本、权重标识、影像来源及输入约定。`input_id` 建议用影像清单、网格和预处理配置的联合摘要。程序检查声明的一致性，无法核实实际取用的影像。
2. 在根目录新建 `my_encoder.py`，提供函数 `encode(lon, lat, years)`。三个参数均为长度 B 的数组，按经纬度和年份读取约定影像并用冻结模型推理，按原顺序返回有限非零的 `[B, D]` NumPy 数组。示意实现见[接入说明](docs/guide.md#模型接入)。
3. 执行以下命令。模型权重和输入影像由你在本地管理，仓库不含统一影像库。

```bash
python tools/encode.py my_encoder recipes/model.json local/model_v1 --batch 256
python score.py local/model_v1 run_model_v1
```

评测两个版本时把候选放前面，例如 `python score.py local/model_v2 run_compare --base local/model_v1`。每个版本必须如实登记，使用相同的 `source` 和 `input_id` 才能成对比较。

## B 评测嵌入向量数据集

1. 复制 [产品登记示例](recipes/dataset.json)，填写来源、版本、网格和编码。将栅格放到 `local/tiles/2021/*.tif` 或 `local/tiles/2021/区域名/*.tif`。应有 CRS 和准确的无效值声明，每个文件包含所有维度。
2. 用采样器将 EPSG:4326 样本中心映射到本地产品网格。仅已确认使用对应 64 维有符号量化规则的产品添加 `--aef-quantized`。浮点产品无需此参数。

```bash
python -m pip install rasterio==1.5.0
python tools/sample.py local/tiles local/product_v1 --entry recipes/dataset.json
python score.py local/product_v1 run_product_v1
```

产品允许缺测。**保留全部 ID，缺测位置填 NaN**。无效训练向量不参与拟合或检索图库，缺失整个训练类别时停止评分。测试缺测保留在分母中，记为未命中，另报覆盖率。比较时任一任务的测试有效率下降都会触发复核或退步判断。

### 已有向量时可直接提交

两榜均可跳过提取步骤。一个目录放 `entry.json` 和 `cover.npz`、`mask.npz`、`search.npz`。每份 NPZ 的 `id` 对应 [data](data) 中该任务的 `*_inputs.csv` 全部划分，`X` 为按 ID 配对的二维数值矩阵。不同版本维数可不同，同一版本三个任务维数应一致。

```python
import numpy as np

# ids 和 vectors 来自同一批样本，文件名与任务对应
np.savez_compressed("cover.npz", id=np.asarray(ids, dtype=str),
                    X=np.asarray(vectors, dtype=np.float32))
```

## 共用基准与计分

参考标签来自 [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221)。20 个城市周边区域与 12 个农牧区域按空间互斥划入训练、验证和测试，分别为 16、6、10 区。训练和测试最近样本中心约 540 千米。[区域索引](GIS/inventory.geojson) · [数量统计](data/summary.csv) · [空间审计](data/audit.json)

|任务|训练|验证|测试|固定评测方法|满分|
|---|---:|---:|---:|---|---:|
|地物分类 cover|2,481|998|1,512|同质点线性分类，Macro F1|40|
|局部分割 mask|63,427|24,374|40,804|连续小窗口逐像元线性分类，mIoU|30|
|语义检索 search|2,396|942|1,452|训练图库、跨区查询，余弦 Top-1|30|
|合计|68,304|26,314|43,768|138,386 条记录|100|

**总分 = 40 × Macro F1 + 30 × mIoU + 30 × Top-1**，三个原始指标均取 0–1。权重是当前协议的设计选择。分类和分割仅在训练集拟合标准化与类别平衡逻辑回归。区域覆盖、重复率和维数作为诊断项，不额外加分。

同榜对比使用 2,000 次按区域配对重采样。默认增幅至少 1 分、95% 差值区间下界大于 0，且无局部退化才判提升。详见[完整规则](docs/guide.md#怎样判断版本进步)。按同协议排名可运行 `python rank.py board.csv run_a run_b`。

> **适用边界**　本版只有一套公开产品标签，含测试答案。得分反映在指定区域读取土地覆盖信息的能力，不能代表所有遥感应用或独立盲测精度。若直接用过这些标签训练，请明确披露。

## 维护与复现

- [详细手册](docs/guide.md) · [实验登记](recipes/实验登记模板.md) · [固定协议](data/suite.json) · [来源与哈希](data/sources.csv)
- `python tools/check.py` 检查评分；`python tools/audit.py` 复核源标签和空间距离。扩展任务前另建协议，禁止临时删题或挑选高分合并。
- 参考产品经裁剪、重编码和抽样。Zanaga 等，ESA WorldCover 2021 v200，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
