<div align="center">

# Think Long, Read Once：推理模型想得再久，也只读一遍输入

<p>
  Jiwei&nbsp;Fang<sup>1</sup> &ensp; Zhirui&nbsp;Fang<sup>2</sup> &ensp; Xiu&nbsp;Li<sup>1,&dagger;</sup>
</p>

<p>
  <sup>1</sup>&nbsp;清华大学 &ensp; <sup>2</sup>&nbsp;南洋理工大学 &ensp; <sup>&dagger;</sup>&nbsp;通讯作者
</p>

<a href="https://arxiv.org/abs/2612.46915">[论文]</a>
&nbsp;
<a href="https://frevor.github.io/think-long-read-once/zh.html">[项目主页]</a>
&nbsp;
<a href="README.md">[English]</a>

</div>

<a href="https://frevor.github.io/think-long-read-once/zh.html">
  <img src="assets/teaser.svg" width="1200" alt="97 个第 2 跳及以上误读样本的注意力稀释与稀疏 K+V 刷新（a），以及 16,619 token 等长同位置样例：60 个事实答对，1,000 个事实答错（b）。">
</a>

本仓库为论文 [Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input](https://arxiv.org/abs/2612.46915)（`arXiv:2612.46915`）的配套代码仓，包含等长同位置对照构造、行级注意力稀释归因与有限 n 高斯 REM 诊断、全层稀疏 KV 手术、最小窗口后缀重放消融、自然文本（Wikipedia 与 MuSiQue）迁移实验、免正则 `ShortKV` 探针，以及全部单源评估台账、校准检索头定义与 10 条带注释的原始推理轨迹（Trace）。

## 环境安装

```bash
git clone https://github.com/Frevor/think-long-read-once && cd think-long-read-once
pip install -r requirements.txt
```

仅需 `numpy` 和 `scipy` 即可在 CPU 上完成统计协议、台账与 REM 理论验证。GPU 实验脚本基于 PyTorch（BF16 权重 + FP32 RoPE 键旋转）与 Hugging Face `transformers>=4.56`（`Magistral-Small-2509` 需 `mistral-common`）。默认直接加载官方 Hugging Face 仓库 ID（遵循 `HF_HOME`）；若需从本地目录加载，可设置环境变量 `QWEN3_8B_MODEL`、`QWEN3_14B_MODEL`、`QWEN3_32B_MODEL` 或 `MAGISTRAL_MODEL_DIR`。

## 快速验证（仅需 CPU）

无需 GPU，即可验证聚类统计原语、主评估台账、9 模型 REM 诊断台账、校准检索头配置以及全部 10 条原始推理轨迹：

```bash
python verify_results.py
```

## 等长同位置对照与候选数量扩展

*对应论文：§3、Table 1、App. A。*

构造与高负载提示逐 token 等长、目标位置对齐的两种 60-事实对照（`Uniform Row Padding`，对应 CLI 参数 `--iso-arm Inline-Metadata`；以及 `Balanced Row Repetition`，对应 CLI 参数 `--iso-arm Exact-Vocab`），并运行规模阶梯、解码对照（`T = 0.6`、`NoWait`）、步边界刷新与 8,192-token 预算敏感性实验：

```bash
# 构造等长、目标位置对齐的对照提示（500 / 1,000 / 2,000 事实）
python src/common/clean_iso_prompts.py --tokenizer Qwen/Qwen3-14B --kind hf --tier 1000 --prompt-mode single --out iso_1000.jsonl

# 运行阶梯规模或等长对照实验（Vanilla, T06, NoWait, Current-Table）
python src/scaling/run_e2_large.py --model Qwen3-14B --arm Vanilla --iso-arm High --input iso_1000.jsonl --out e2_14b_high.jsonl --max-new-tokens 3072

# Magistral-24B 步边界刷新频率对照（24-64 token 步边界触发）
python src/scaling/run_magistral_reread_step.py --min-gap 24 --max-gap 64

# 8,192-token 输出预算敏感性验证（App. A.2, Table A.3）
python src/scaling/run_p4_8k_cap.py --model Qwen3-14B --max-new-tokens 8192
```

<details>
<summary><strong>常用参数说明</strong></summary>

| 脚本 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| `clean_iso_prompts.py` | `--tier` | 必填 | 候选事实表规模（`500`、`1000`、`2000`） |
| `clean_iso_prompts.py` | `--prompt-mode` | `single` | 独立单问（`single`）或捆绑多问（`bundled`）提示 |
| `clean_iso_prompts.py` | `--small`, `--high`, `--tables-dir` | `data/2wiki` | 指定 60-事实基线 / 高负载输入 JSONL 文件或表目录 |
| `run_e2_large.py` | `--arm` | `Vanilla` | 解码策略（`Vanilla`、`T06`、`NoWait`、`Current-Table`） |
| `run_e2_large.py` | `--iso-arm` | `None` | 等长对照臂：`High`、`Inline-Metadata`（= `Uniform Row Padding`）、`Exact-Vocab`（= `Balanced Row Repetition`） |
| `run_p4_8k_cap.py` | `--max-new-tokens` | `8192` | 12 张留出高负载表上的扩展生成上限 |

</details>

## 注意力稀释归因与高斯 REM 标度律

*对应论文：§4、Fig. 2、App. B。*

在 9 个模型上计算平移不变的 Micro-Shapley 与 Aumann-Shapley（IG）行级对数赔率稀释归因，在 CPU 上复现零参数有限 n 高斯 REM 蒙特卡洛预测与 Pitman-Yor 积分表（`seed = 42`），并执行精确聚类检验：

```bash
# 9 模型行级 Shapley 与 Aumann-IG 稀释归因
python src/theory/shapley_gauge_inv.py --root /path/to/mechanism_logs --out-json shapley_9models.json --out-md shapley_9models.md --micro-perms 64

# 有限 n 高斯 REM 蒙特卡洛、Pitman-Yor 积分与 Corollary 1.1 数值验证（CPU）
python src/theory/rem_finite_n_diag.py --out rem_diag_repro.json
```

`src/theory/stats_protocol.py` 实现了精确动态规划聚类 Wilcoxon 符号秩检验、未中心化聚类和 McNemar 评分检验（cf. Obuchowski, 1998）、按表聚类自助置信区间（`20,000` 次重采样）、逐步 Holm-Bonferroni 校正以及 ICC/DEFF 诊断。

## 稀疏 KV 手术、重放窗口与对比基线

*对应论文：§5、Table 2、Fig. 3、App. C。*

在 `N = 97`（`G = 47`）条冻结的第 2 跳及以上误读分支上运行 9 臂因果 KV 替换矩阵与定向回滚，扫描后缀重放窗口 `w in {1, 8, 16, 32, 64, Full}`，并评测静态 KV 掩码与事后 `beta` 锐化基线：

```bash
# 9 臂稀疏 K+V 手术（刷新 0.23% 被提及行）与在线稀疏刷新
python src/kv_surgery/run_p0_singleq.py --model Qwen3-14B --mode both --target-branches 25

# 最小后缀重放窗口消融（w = 1, 8, 16, 32, 64）与 5 项双线性分解
python src/kv_surgery/run_b1_zero_replay.py --model Qwen3-14B --mode run --tail-spans 1,8,16,32,64

# 静态 KV 掩码（Mask-Calib9 / Mask-Oracle）与实证 beta 锐化
python src/kv_surgery/run_p4_baselines.py --model Qwen3-14B --run-unit-test-first
```

<details>
<summary><strong>常用参数说明</strong></summary>

| 脚本 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| `run_p0_singleq.py` | `--mode` | 必填 | `unit_test`、`surgery`（9 臂矩阵 + 回滚）、`online_sparse` 或 `both` |
| `run_p0_singleq.py` | `--tables-dir` | `data/2wiki` | 2Wiki 事实表 JSONL 目录（亦支持 `$TABLES_DIR`） |
| `run_b1_zero_replay.py` | `--tail-spans` | `1,8,16,32,64` | 逗号分隔的尾部重放窗口 `w`（`w=1` 为零重放原地覆盖） |
| `run_b1_zero_replay.py` | `--skip-full-replay` | 关闭 | 跳过完整前缀重放参考臂 |
| `run_p4_baselines.py` | `--run-p4b-too` | 关闭 | 在 `N = 97` 基线后复用权重连续运行 8,192 上限扫描 |

</details>

## 自然文本迁移与免正则 ShortKV 探针

*对应论文：§6、Fig. 4、App. D--E。*

评测维基百科 20→320 段落扩展与等算力无状态刷新对照，在通用域 MuSiQue 上运行段落级稀疏 `K+V` 手术与免正则检索头路由，并测试 `ShortKV` 探针的离线与在线表现：

```bash
# 维基百科 20 -> 320 多跳散文扩展及有状态 vs. 无状态刷新
python src/prose_and_shortkv/run_p1_2wiki_prose.py --model Qwen3-14B --mode eval

# 等算力重复无状态刷新对照（App. D.1）
python src/prose_and_shortkv/run_b3_prose_iso_compute_qo.py --model Qwen3-14B --mode run

# 通用域 MuSiQue 段落级稀疏 K+V 手术与免正则 Top-3 路由
python src/prose_and_shortkv/run_b2_prose_sparse_kv.py --model Qwen3-14B --benchmark e3_musique --shortkv-top-k 3

# 免正则 ShortKV 路由器（离线手术 + 在线部署）
python src/prose_and_shortkv/run_p2_attn_sparse.py --model Qwen3-8B --mode both --head-mode calib9
```

`src/prose_and_shortkv/attn_sparse_engine.py` 实现了 `ShortKV` 短缓冲区路由器（Algorithm E.1）。

## 数据与台账

论文所有表格与图表均由 `data/` 下的单源 JSON 台账、校准检索头与原始轨迹文件支撑。提示构造脚本基于以下三个公开基准，使用时请引用原数据集：

| 文件 / 数据集 | 范围 | 说明 / 来源 |
|---|---|---|
| `data/ledger_v11_1.json` | 全部主实验 | 支撑 Table 1--2、Fig. 1--4 与 Appendix A--E 的单源数值台账 |
| `data/rem_finite_n_diag.json` | 9 模型（4 家族） | 有限 n 高斯 REM 曲线、Pitman-Yor 表、Shapley 与原始正态性审计 |
| `data/traces_v11_1.json` | 10 条原始 Trace | 带注释的贪婪推理轨迹（含等长对照、BCU 变化、`Qwen3-32B` 静态 V 毒化、散文误计及 `Maj@16` 盲点 `w2v2_hold_10 q=4`） |
| `data/heads/*.heads.json` | 4 个主力模型 | 在 GraphWalks 上校准的 9 个检索头，供因果手术与 `ShortKV` 使用 |
| `data/shapley_gauge_inv_9models.json`, `data/gems_z1_z4.json` | 9 模型 | 支持 CPU 端到端重跑 `src/theory/rem_finite_n_diag.py` 的精简输入 |
| 2WikiMultiHopQA | 关系表（`60`--`2,000` 事实）与维基百科段落（`20`--`320` 段） | [Ho et al. (COLING 2020)](https://aclanthology.org/2020.coling-main.580/) |
| GraphWalks | 9 模型注意力标度实验（`60`--`2,000` 行） | [openai/graphwalks](https://huggingface.co/datasets/openai/graphwalks)（OpenAI, 2025） |
| MuSiQue | 桥接不透明通用域问答（`N = 120`，`N = 52` 失败分支） | [Trivedi et al. (TACL 2022)](https://aclanthology.org/2022.tacl-1.31/) |

## 评测模型

所有实验均使用未修改的开源权重（BF16 推理，KV 写回采用 FP32 RoPE 键旋转）。

| 键名 | 模型权重 | 论文中的角色 | 高负载档位 |
|---|---|---|---|
| `Qwen3-8B` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 主力模型（对照、理论、手术、散文、`ShortKV`、`Maj@k`） | `1,000` 事实（等长对照 `500`） |
| `Qwen3-14B` | [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 主力模型（对照、理论、手术、散文、`ShortKV`） | `1,000` 事实 |
| `Qwen3-32B` | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 主力模型（对照、理论、手术、散文、`ShortKV`） | `1,000` 事实 |
| `Magistral-24B` | [mistralai/Magistral-Small-2509](https://huggingface.co/mistralai/Magistral-Small-2509) | 主力模型（对照、理论、手术、散文、`ShortKV`） | `2,000` 事实 |
| `Qwen3-4B` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 跨架构注意力标度实验（§4, Fig. 2b） | `1,000` 行（GraphWalks） |
| `R1-Llama-8B`（台账键 `Llama-3.1-8B`） | [deepseek-ai/DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) | 跨架构标度与原始正态性审计（§4, App. B） | `1,000` 行（GraphWalks） |
| `Gemma-4-E4B` | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 跨架构注意力标度实验（§4, Fig. 2b） | `1,000` 行（GraphWalks） |
| `Gemma-4-12B` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | 跨架构注意力标度实验（§4, Fig. 2b） | `1,000`--`2,000` 行 |
| `Gemma-4-31B` | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 跨架构注意力标度实验（§4, Fig. 2b） | `1,000`--`2,000` 行 |

## 引用

```bibtex
@misc{fang2026thinklong,
  title         = {Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input},
  author        = {Jiwei Fang and Zhirui Fang and Xiu Li},
  year          = {2026},
  eprint        = {2612.46915},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.46915}
}
```

## 开源协议

基于 [MIT License](LICENSE) 发布。
