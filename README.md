# RSBench 3.0 · 遥感嵌入评测框架

RSBench 用同一批地理样本、固定的数据划分和评分规则，比较遥感基础模型的嵌入向量与下游应用。它回答两个不同的问题：**换了嵌入，地物信息是否更容易提取？固定嵌入后，换了小模型，业务效果是否改善？**

默认基准覆盖 **45 个区域、5 项任务、176,799 条评测记录**。仓库提供公开产品标签、采样坐标、评测代码和可复算的示例。参评者提供自己的向量或预测，无需上传模型权重。

[快速开始](#快速开始) · [框架与赛道](#框架与赛道) · [数据选取与划分](#数据选取与划分) · [接入自己的模型](#接入自己的模型) · [打分机制](#打分机制) · [扩展评测任务](#扩展评测任务) · [19 页手册](评测框架与打分手册.pdf)

> [!IMPORTANT]
> 本仓库公开测试标签和源栅格，适合复现、研究和内部版本回归。成绩衡量模型在留出区域复现参考产品的能力。需要盲测时，请另设未公开的独立测试集。模型若用过同源标签训练或直接输入 DEM，应在报告中披露。

## 快速开始

已有示例预测，可先验证评分程序。以下命令在仓库根目录运行，推荐 Python 3.13 和独立虚拟环境。

```bash
git clone https://github.com/lipingaaa/RSBench.git
cd RSBench
python -m pip install -r requirements.txt
python tools/check.py
python score.py examples/location run_demo --base examples/constant --track application
```

用浏览器打开本地 `run_demo/index.html`。也可直接查看 [示例得分表](examples/result/scores.csv) 和 [类别诊断](examples/result/classes.csv)。每次运行都要指定**新输出目录**，以保护已有结果。

**预期结果**：常数向量基线 15.09 分，位置向量候选 31.32 分，净增 16.23 分。程序判为「局部退化需复核」，因为检索下降了 7.16 分，部分地类也退化了。两个对照都没有读取影像，分数只用于检查程序和地理偏差。运行 `python tools/control.py run_controls` 可从头生成这两套向量并训练线性探针。

## 框架与赛道

![RSBench 评测流程。冻结样本与协议后，选择嵌入探针或外部预测，经五项评分得到成绩、版本差值和排名。](docs/architecture.svg)

|要验证的问题|选择的赛道|你提供什么|程序固定什么|
|---|---|---|---|
|新版向量是否更容易被简单模型利用？|`linear` 主榜|冻结的向量矩阵|训练集标准化，类别平衡逻辑回归 C=1，回归用 Ridge α=1|
|换成非线性小模型，优势是否保留？|`forest` 辅榜|相同的向量矩阵|随机森林 300 棵树，特征采样 sqrt，种子 42，分类启用类别平衡|
|自研下游模型或完整方案是否改善？|`application` 应用榜|外部模型的测试预测|使用相同的参考标签和评分函数，跳过内置训练|

两个向量榜的检索任务都直接比较原始向量的余弦相似度。固定探针只用训练集拟合，验证集不参与调参。外部模型只能在验证集选参数和阈值，训练预算由提交方记录。

**归因建议**：只比较底座时，固定传感器、时间窗、样本、探针和训练预算。只比较小模型时，固定嵌入。两端都变了，分别运行「旧嵌入 × 旧头」「新嵌入 × 旧头」「旧嵌入 × 新头」「新嵌入 × 新头」四组实验，避免把小模型或输入源的收益全部算给编码器。

|环节|代码入口|职责|
|---|---|---|
|冻结基准|[protocol.py](protocol.py)|校验划分、类别、权重与 ID，生成提交模板和哈希|
|提取向量|[tools/sample.py](tools/sample.py)|按 WGS84 坐标采样本地多波段 GeoTIFF|
|模型推理|[probes.py](probes.py)|训练固定探针、执行检索或读取外部预测|
|评分与比较|[metrics.py](metrics.py) · [score.py](score.py)|计算任务分、加权总分、配对区间和复核标记|
|结果发布|[report.py](report.py) · [rank.py](rank.py)|导出 HTML、CSV、JSON，核对结果能否同榜|

## 数据选取与划分

### 为什么选择这三种产品

筛选条件包括可定位到地理坐标、时间含义明确、标签规则统一、来源和许可可追溯。默认用 **2021 年**的嵌入，变化任务另外需要 **2020 年**同址向量。

|参考产品|选用理由与采样方式|解释限制|
|---|---|---|
|[ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access)，约 10 米|统一地物分类图，支持同质点分类、连续小窗口分割和跨区检索|三项共享标签来源，可能与参评模型使用相同传感器|
|[Hansen GFC 2024 v1.12](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html)，约 30 米|逐像元记录树冠损失年份，适合双时相回溯识别|负例筛选使用截至 2024 年的记录，不能解释为提前预警或真实损失率|
|[Copernicus DEM GLO-30](https://doi.org/10.5270/ESA-c5d3d65)，约 30 米|提供以米为单位的连续地表高程，考查静态信息提取能力|主要观测期为 2011–2015 年，含地物高度，不能作为 2021 年实测树高|

### 先隔离区域，再在区内抽样

同一命名区域的样本在所有任务中只归属一个集合。20 个城市周边区域同时取地表覆盖和高程，12 个乡村农牧区补充地表覆盖，另有 13 条树冠变化样带。区域是抽样范围，不代表完整行政区或全球面积比例。

|任务文件名|训练集|验证集|测试集|合计|测试区数|
|---|---:|---:|---:|---:|---:|
|地物分类 `cover`|2,481|998|1,512|4,991|10|
|语义分割 `mask`|63,427|24,374|40,804|128,605|10|
|语义检索 `search`|2,396|942|1,452|4,790|10|
|树冠损失 `loss`|8,367|2,867|6,699|17,933|5|
|地表高程 `height`|10,240|4,096|6,144|20,480|6|
|**合计**|**86,911**|**33,277**|**56,611**|**176,799**|**15 个去重区域**|

训练、验证、测试分别覆盖 **22 / 8 / 15** 个不同区域。按全部任务样本中心计算，训练与测试最近约 **415.4 km**，训练与验证约 252.6 km，验证与测试约 503.1 km。相邻像元相关，记录数不能视为独立样本数。这里验证跨区域迁移，尚不覆盖跨年预测或预训练数据重叠审计。

[城市锚点](source/regions.csv) · [农牧区锚点](source/rural.csv) · [变化样带](source/forest.csv) · [GIS 空间索引](GIS/inventory.geojson) · [各类数量](data/summary.csv) · [距离审计](data/audit.json)

<details>
<summary><strong>展开查看标签编码、有效掩膜和采样细则</strong></summary>

- **五类字典**：0 树木（源编码 10），1 灌草（20、30），2 耕地（40），3 建成区（50），4 永久水体（80）。其他地类统一忽略。**0 是有效类别**。
- **分类与检索**：每区一个 1024 × 1024 源窗口，划为 16 个子块。在中央预留区外每隔 8 像元选候选点，要求 3 × 3 邻域标签一致。各类打乱后交替分给分类和检索，每类每块每任务最多 3 个点。两者位置不重复。
- **分割**：每个子块中央保留 16 × 16 连续小窗口。512 个窗口中排除 [2,467 个忽略位置](data/mask_ignore.csv)，保留 128,605 个有效像元。默认按像元读出地类，不评估整景或实例边界。
- **树冠损失**：每条样带选 32 段，每段每类最多取 24 点。`lossyear=21` 编为 1，`lossyear=0` 编为 0，其他年份排除。负例可能包含非林地和水面。
- **高程**：每区在源窗口中从行列索引 16 开始，间隔 32 像元取点，每区 1,024 点。沿海负高程可能有效。
- **栅格审计**：65 个源窗口位于 [source/tiles](source/tiles)，129 个任务栅格位于 [GIS](GIS)。离散图的 255 和高程图的 −9999 表示未取样位置。清单的 `row,col` 相对源窗口，不能直接在裁剪后的 GIS 栅格上使用。详见 [离线构建脚本](tools/build.py) 和 [逐条核验脚本](tools/audit.py)。

</details>

## 接入自己的模型

先选择输入形式。**已有年度嵌入栅格**走 A，**能在代码里直接提取向量**走 B，**已用自己的小模型推理**走 C。A 和 B 最终都生成相同的 NPZ 接口。

|文件|给谁用|内容|
|---|---|---|
|`data/<任务>_inputs.csv`|向量提取方|全部样本的 ID、分组、经纬度和年份，无标签|
|`data/<任务>_trainval.csv`|外部小模型训练方|仅 train、val 的 ID、划分和标签|
|`data/<任务>_submit.csv`|预测提交方|测试集 ID 和待填的 pred 列|
|`data/<任务>.csv`|评测方|含测试答案的完整清单，评分时校验哈希|

### A. 已有年度嵌入 GeoTIFF

安装可选依赖 `python -m pip install rasterio==1.5.0`。将每个版本按年份放置，文件名自定。工具也支持 `年份/区域名/*.tif`，优先读取区域目录。

```text
raster_v2/
├── 2020/      # 仅 loss 所需的前期栅格
│   └── tile_001.tif
└── 2021/      # 所有任务所需的后期栅格
    └── tile_001.tif
```

```bash
python tools/sample.py raster_v1 V1
python tools/sample.py raster_v2 V2
```

每个 TIFF 必须含完整向量波段、正确的 CRS 和 NoData 信息。程序将经纬度转换到栅格坐标系，取落点所在像元，重叠时取首个有效值。缺失覆盖会报错。仅在确定使用对应 64 维有符号量化规则时附加 `--aef-quantized`，浮点向量无需此开关。

### B. 直接导出自有模型的向量

一个版本一个目录，默认包含 `cover.npz`、`mask.npz`、`search.npz`、`loss.npz`、`height.npz`。每个文件含字符串数组 `id` 和有限数值矩阵 `X`，形状为 `[N, D]`。N 是该任务**全部划分**的样本数，D 可随模型版本变化。按 ID 对齐，不依赖行序。

下面的适配函数只需要传入自己的批量提取函数 `encode`。它应接收等长的经度、纬度、年份数组，按输入顺序返回对应的二维特征矩阵。经纬度使用 EPSG:4326。

```python
import csv
from pathlib import Path
import numpy as np

def export_embeddings(encode, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    for task in ("cover", "mask", "search", "loss", "height"):
        with open(f"data/{task}_inputs.csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ids = np.array([r["id"] for r in rows], dtype=str)
        lon = np.array([float(r["lon"]) for r in rows])
        lat = np.array([float(r["lat"]) for r in rows])

        def features(field):
            years = np.array([int(r[field]) for r in rows])
            x = np.asarray(encode(lon, lat, years), dtype=np.float32)
            if x.ndim != 2 or len(x) != len(ids) or not np.isfinite(x).all():
                raise ValueError(f"{task} 的特征形状或有效值异常")
            return x

        x = features("year")
        if task == "loss":
            prev = features("first_year")
            if prev.shape != x.shape:
                raise ValueError("两期特征维度必须一致")
            x = np.hstack([prev, x, x - prev, np.abs(x - prev)])
        np.savez_compressed(out / f"{task}.npz", id=ids, X=x)

# 接入自己的模型后调用，例如 export_embeddings(my_model.encode, "V2")
```

双时相差分要求向量轴跨年对齐。若单期为 64 维，损失任务的 X 应为 **17,933 × 256**。检索不接受零向量。空间块、ID、行序和参考标签仅用于管理或评测，不应当作模型特征。

```bash
# 单模型评分
python score.py V2 run_single
# 比较两个版本，候选在前，旧版放在 --base 后
python score.py V2 run_linear --base V1
python score.py V2 run_forest --base V1 --track forest
```

### C. 使用自己的下游小模型

只用 `*_trainval.csv` 中的训练集拟合，验证集选择模型和阈值。复制 `*_submit.csv`，填写 `pred` 后保存为 `predictions_v2/<任务>.csv`，每个文件只交测试 ID。以 `cover.csv` 为例，下面的预测值仅为格式示意。

```csv
id,pred
cover_Harbin_61_229,3
```

分类、分割交 0–4 的类别，检索交最近图库样本的类别，变化交 0 或 1，高程交以米为单位的连续值。缺失、重复、额外 ID 或非法类别都会被拒绝。五任务总榜必须提交全部五份文件。

```bash
python score.py predictions_v2 run_app --base predictions_v1 --track application
```

## 打分机制

### 单项分怎样换算成总分

先汇总每个任务的所有有效测试样本，再计算主指标。默认权重见 [data/suite.json](data/suite.json)。三个 WorldCover 任务共占 50 分，变化占 30 分，静态回归占 20 分。分割像元多不会额外增加它的权重。这是本套件的工程约定。

|任务|单项分（0–100）|权重|位置对照单项分|计入总分|
|---|---|---:|---:|---:|
|地物分类|各类 F1 的算术平均 × 100|20%|18.3705|3.6741|
|语义分割|各类 IoU 的算术平均 × 100|20%|10.9630|2.1926|
|语义检索|首位同类命中数 ÷ 全部查询数 × 100|10%|21.6253|2.1625|
|树冠损失|2021 年损失类 F1 × 100|30%|45.5579|13.6674|
|地表高程|100 × s ÷ (s + 测试 MAE)|20%|48.1057|9.6211|
|**总计**|**各单项分乘权重后相加**|**100%**| |**31.3177**|

- **分类、分割、变化**：TP 为正确检出，FP 为误报，FN 为漏报。`F1 = 2TP / (2TP + FP + FN)`，`IoU = TP / (TP + FP + FN)`。某类有真值却完全没被预测时，该类计 0 分。损失识别示例中 TP=1,523、FP=2,304、FN=1,336，因此正类 F1 得 45.56 分。
- **检索**：训练集为图库，测试集为查询，按余弦相似度取第一名，同分取冻结图库顺序最靠前者。位置对照命中 314 / 1,452。
- **回归**：s 是训练标签相对于训练中位数的平均绝对偏差。默认 s≈450.229 米，位置对照 MAE≈485.688 米，故得 48.11 分。业务验收仍看原单位的 MAE、RMSE 和 R²。

总分使用未舍入数值。混淆矩阵的行是真值、列是预测。类别和区域诊断不重复加分，也不会再次扣分。

### 如何判断新版是否进步

比较时计算 **Δ = 候选总分 − 基线总分**。按测试区域做 2,000 次配对贝叶斯自助重采样，同一区域在两个模型和相关任务间共享随机权重。每次重算指标与总分差，取差值的 2.5% 和 97.5% 分位数。区间只反映当前区域构成变化，不含训练随机性和系统性标注误差。

按下列顺序命中第一条即给出判断。默认 `margin=1`、`guard=5`，单位为分。

|顺序|条件|结论|
|---:|---|---|
|1|套件未封版，或任一任务测试区少于 5 个、测试块少于 20 个，或任一离散类别覆盖少于 10 个测试块|仅探索|
|2|Δ ≤ −1 且区间上界 < 0|退步|
|3|任一加权前的任务分或受检类别分下降超过 5 分|局部退化需复核|
|4|Δ ≥ 1 且区间下界 > 0|提升|
|5|其余情况|证据不足|

分割检查各类 IoU，其他离散任务检查各类 F1，回归只看任务分。示例中总分差的区间为 **[+7.02, +21.60]**，但检索下降 7.16 分，所以第 3 条优先于第 4 条。[查看触发复核的类别](examples/result/classes.csv)。

## 扩展评测任务

若只需要一部分任务，建立独立专项榜并重跑基线。不要在默认榜漏交某项后临时分配权重。[Land-1.0 示例](recipes/land.json) 只考分类（70%）和检索（30%）。

```bash
python protocol.py recipes/land.json my_dev
# 审核后生成新的冻结目录
python protocol.py recipes/land.json my_release --lock
python score.py examples/location run_land --suite my_release/suite.json --track application
```

同一位置对照在专项榜约 **19.35 分**。这与五任务总分不可直接比较。

1. 为每个任务准备 CSV。必需字段为 `id,split,block,region,year,label`，栅格取样补充 `lon,lat`，双时相再加 `first_year`。离散类别从 0 连续编号，每个集合覆盖所有类别。回归登记单位。
2. 定义划分。程序检查已有划分，组卷者负责先合并重叠地块和邻近样本。`spatial` 要求块互斥，`region` 再要求地区互斥，`future` 要求块互斥且年份依次递增，`joint` 同时要求跨区和跨年。
3. 复制配方，设置任务名、数据集版本、清单相对路径、类别表或单位。每个任务权重为正且总和为 1。可选类型为 `classification`、`segmentation`、`retrieval`、`change`、`regression`。当前接口接收标量标签，目标框和多标签任务需要扩展适配与指标代码。
4. 冻结后保存配置、样本清单和摘要。修改区域、标签、权重、阈值或算法时升级版本并重测双方。`--lock` 只冻结协议，不提供标签访问控制。

## 复核与排名

|报告文件|用途|
|---|---|
|`index.html`、`scores.csv`|阅读总分，核对每项贡献、差值和区间|
|`classes.csv`、`regions.csv`|定位退化类别和地区。区域表给出 OA 或 MAE，不能替代任务主指标|
|`predictions.csv`|追溯到每个样本的 ID、参考值及预测|
|`report.json`、`protocol.json`|归档指标、配置、哈希与环境信息|

```bash
python rank.py board.csv examples/result examples/null_result
```

排行榜只合并协议摘要、赛道、计分代码和运行环境一致的报告。用 [实验登记模板](recipes/实验登记模板.md) 记录观测时窗、监督来源、成本和运行预算。排行榜说明名次，版本升级仍应针对指定基线做成对比较。

## 数据来源与署名

源产品经过裁剪、重编码和抽样。[来源索引](data/sources.csv) 记录原始地址、数据区间和哈希。各数据源分别适用其许可。

- Zanaga 等，[ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
- Hansen 等，[High-Resolution Global Maps of 21st-Century Forest Cover Change](https://doi.org/10.1126/science.1244693)，UMD/GLAD 2024 v1.12 更新，使用 `lossyear`，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [Copernicus DEM GLO-30 使用说明](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)。produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
