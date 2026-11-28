# POCA2SL

[English](README.md)

POCA2SL 将合成致死（SL）预测、干预对齐的图解释和文献辅助的生物学解读连接起来。本仓库提供代码、配置和示例；数据与模型权重可从 Zenodo 下载。

## 直接查看案例

[三个基因对案例](examples/README.md)展示了模型分数、模态贡献、选中的图关系、删边响应，以及 Agent 生成的中文报告和关系图。直接打开即可阅读，无需安装、下载资产或配置 API。

## 下载数据和模型

引用资产包时请使用 [Zenodo 记录（DOI：10.5281/zenodo.24618967）](https://doi.org/10.5281/zenodo.24618967)。

- [`POCA2SL_assets_v1.zip`（1.4 GB）](https://zenodo.org/records/24618967/files/POCA2SL_assets_v1.zip?download=1)
- [SHA-256 校验文件](https://zenodo.org/records/24618967/files/POCA2SL_assets_v1.zip.sha256?download=1)

资产包包含图预训练输入、已训练的图编码器、泛癌基因特征和数据划分、15 个泛癌预测头及基因图邻域。下载后无需重新训练即可运行泛癌预测和解释。资产包不包含可直接加载的癌种专用预测头，也不包含完整的 Agent 回放归档。

将两个文件下载到 Git 仓库以外的同一个目录。在该目录下校验并解压，再设置 `ASSETS`。它应指向直接包含 `SHA256SUMS` 和 `pan_features/` 的那一层。

```bash
sha256sum -c POCA2SL_assets_v1.zip.sha256 &&
  unzip POCA2SL_assets_v1.zip &&
  export ASSETS="$PWD/POCA2SL_assets_v1"
```

## 安装与资产校验

在同一终端切换到仓库根目录，运行以下命令：

```bash
python -m pip install '.[workflow]'
poca2sl-assets --assets "$ASSETS" --checksums
```

请安装与运行设备匹配的 PyTorch 和 PyTorch Geometric（PyG）。自行预训练还需要和当前 PyTorch 环境匹配的 `pyg-lib`。Agent 使用 POSIX 文件锁。未指定设备时，模型命令默认使用 CPU。

## 快速开始：预测、解释和生成报告

### 用训练好的泛癌模型预测

```bash
poca2sl-predict-pan --assets "$ASSETS" --pair FANCD2 PARP1
```

默认使用泛癌 `CV3` 的 `fold_3` 检查点。无需重新训练、GPU 或 API 密钥。批量预测时，用 `--pairs pairs.csv` 替代 `--pair`；CSV 需要有 `gene_a` 和 `gene_b` 两列。两个基因都要在资产的特征索引里，但它们的组合不必出现在测试折中。单纯预测不需要图邻域文件。

### 解释基因对并准备 Agent 输入

```bash
poca2sl-explain FANCD2 PARP1 --assets "$ASSETS" --cv CV3 --fold 3 \
  --output explanation.json --agent-case agent-case
poca2sl-agent build-evidence --case agent-case --output agent-evidence
```

`explanation.json` 记录可用的模态贡献、消息归因、选中的消息组，以及对这些消息执行删边干预后的预测变化。`--agent-case` 另外生成 Agent 可直接读取的 `agent-case/`。第二条命令检查证据并整理关系结构，**不会调用大语言模型，也不会生成报告**。上述步骤均可离线运行。

解释前可用 `poca2sl-assets --for explain --genes GENE_A GENE_B --assets "$ASSETS"` 检查两个基因的输入。想在 CPU 上快速检查流程，可改用邻域较小的 `XKRY GAGE12I`，并加上 `--steps 8`。正式分析保留默认的 1024 个积分点；较大的图邻域建议使用 `--device cuda`。若没有满足当前预算的消息集合，命令会报错，可以显式指定其他 `--budget`，程序不会自动调整。

### 生成 Agent 报告

使用自己的模型服务地址、模型名和 API 密钥。下面的 `read -rs` 会隐藏密钥输入。

```bash
export POCA2SL_LLM_URL='https://your-provider.example/v1'
export POCA2SL_LLM_MODEL='your-model'
read -rs POCA2SL_LLM_API_KEY
export POCA2SL_LLM_API_KEY
poca2sl-agent run --case agent-case --output new-report
```

服务商须支持原生工具调用和用量回报。新案例默认使用 Responses 接口；使用兼容的 Chat Completions 服务时，在运行命令末尾加 `--api chat_completions`。运行时会将解释证据发给配置的模型服务，将文献查询发给 Europe PMC。仓库不附带项目 API 凭据。

成功后，`new-report/report.md` 是报告正文，`new-report/technical_appendix.md` 是证据附录，`new-report/structure_diagram.md` 是关系图。Agent 保留论文采用的检索、证据与引用校验、读回和修订流程。

## 训练泛癌模型

### 直接使用已训练的图编码器

资产中的 `pan_features/kg.npy` 是与随包图编码器匹配的图嵌入。可以跳过图预训练，只训练泛癌预测头：

```bash
poca2sl-train-pan --assets "$ASSETS" --cv CV3 --fold 3 --output pan-cv3-f3 --device cuda
```

脚本使用训练折中的基因拟合特征标准化参数，通过验证集 AUPR 选模，再在测试折上评价。需要在预测或解释中使用新训练的预测头时，传入 `--head-dir pan-cv3-f3`。

### 自行预训练图编码器

```bash
PYTHONHASHSEED=20260623 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  poca2sl-pretrain --assets "$ASSETS" --output pretrained --device cuda
PYTHONHASHSEED=20260623 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  poca2sl-pretrain --assets "$ASSETS" --output pretrained \
    --resume --epochs 80 --device cuda
poca2sl-embed --assets "$ASSETS" \
  --encoder-checkpoint pretrained/best_encoder_state_dict.pt --output kg-retrained.npy --device cuda
```

预训练使用从知识图谱得到的基因对上下文监督和关系恢复任务，不使用 SL 标签。续训会恢复最近的训练状态，包括优化器、学习率调度器和随机数状态。命令读取资产中整理好的预训练输入，不直接读取上游数据库的原始表。PyG 图和完整训练检查点包含由 PyTorch 序列化的 Python 对象，只应加载可信来源的文件。

使用新编码器训练泛癌预测头时，在 `poca2sl-train-pan` 命令中加上 `--kg-cache kg-retrained.npy`。预测时也需要传入同一份缓存。请保留 `poca2sl-embed` 生成的配套元数据文件。

## 使用新训练的模型做解释

```bash
poca2sl-explain FANCD2 PARP1 --assets "$ASSETS" --cv CV3 --fold 3 \
  --head-dir pan-cv3-f3 --output explanation.json --device cuda
```

如果使用自行预训练的图编码器，还需传入 `--kg-cache kg-retrained.npy` 和 `--encoder-checkpoint pretrained/best_encoder_state_dict.pt`。省略 `--head-dir` 时使用随包提供的对应预测头。两个基因都需要有特征和图邻域。在测试折里的基因对按原推理批次计算；不在该折中的基因对则单独计算。

命令使用预测头的 `modality_reference.pt` 或训练折计算模态 Shapley 值，并计算图端点贡献、消息积分梯度（IG）、Gradient × Mask 和 Final-D-local 解释集合。它先用归因筛选消息组，再实际删边、重新计算注意力并重评分，最后在指定消息预算下测量所选集合的联合响应。默认消息预算为 10。

公开命令在两个配对上下文中计算消息归因，但只导出平均分。论文评价脚本会缓存第一层消息张量，公开命令则在各积分点重新运行门控编码器。这个命令不包含字段级归因、配对算子归因或完整的解释基准与重采样分析。重新生成的嵌入和新训练结果尚未与随包版本做逐位一致性验证。

## 复用解释和回放案例

已经有本版本生成的 `explanation.json` 时，不必重新做图解释，可以直接打包为 Agent 输入：

```bash
poca2sl-agent pack-explanation --input explanation.json --assets "$ASSETS" --output agent-case
```

证据包记录实际使用的预测模型和编码器，并纳入资产中可用的本体定义；新案例不标记为论文原始归档。若有完整的论文案例归档，可以不调用 API 进行回放：

```bash
poca2sl-agent replay --case /path/to/archived-run --output paper-report
```

Agent 实现在 [`src/poca2sl/agent`](src/poca2sl/agent)。`evidence_to_claim` 根据证据记录核验报告中的主张，`prediction` 解释归因结果与模型分数的关系，`interpretation` 根据图结构生成解读报告。三个工作流共用 `literature` 中的 Europe PMC 文献检索代码。

## 复核归档结果

```bash
poca2sl-reproduce pan-replay --assets "$ASSETS" --output results
poca2sl-reproduce main-table --assets "$ASSETS" --output results
poca2sl-reproduce explanation-tables --assets "$ASSETS" --output results
```

| 命令 | 可以复核的内容 |
| --- | --- |
| `pan-replay` | 加载随包预测头，重新运行泛癌测试折推理。 |
| `main-table` | 从已保存的预测重算 POCA2SL 在泛癌和八癌种的指标，不生成基线列。 |
| `explanation-tables` | 从已保存的干预记录重算解释评价的汇总指标。 |

这些命令不重新训练八癌种模型、基线或消融变体，也不重新运行完整的解释基准。归档结果重算与从头重跑实验是两回事。

## 外置资产结构

```text
pretraining/pair_context/{pair_context_pairs,pair_context_labels}.parquet
pretraining/edge_recovery/{kg_ssl_candidate_edges,kg_ssl_schema_aware_batch_plan}.parquet
pan_features/{gene_index.parquet,tcga_source_slices.json,kg.npy,tcga.npy,ppi.npy,pathway.npy,depmap.npy}
graph/{encoder.json,encoder.pt,kg_hetero.pt,canonical_edges.parquet,gene_registry.parquet}
graph/subgraphs/<shard>/<gene>.npz
knowledge/{terms.json,raw/<record>.json}
predictions/PAN/<CV>/fold_<0-4>/{train.parquet,validation.parquet,split.parquet,head.json,head.pt}
predictions/PAN/<CV>/fold_<0-4>/modality_reference.pt
predictions/<cohort>/<CV>/fold_<0-4>/saved.parquet
explanation/{deletion_logits.parquet,coalition_responses.parquet}
```

三个数据划分表包含 `pair_key`、`gene_a`、`gene_b` 和二元 `label`。如需使用放在其他目录的划分文件，可传入 `--split-dir`。图资产包含编码器权重、结构配置以及支持基因的邻域和消息来源记录。资产中的本体定义（`knowledge/`）和预计算模态参考（`modality_reference.pt`）是可选项。
