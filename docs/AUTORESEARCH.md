# 固定预算的自主实验

`python main.py autoresearch` 适用于已有任务描述、可修改的实现和可执行评测器的实验。框架先测基线，再按剩余时间选择、修改和评估候选。搜索结束时封存选中的候选及其谱系。

## 复跑高斯压缩实验

在仓库根目录使用 Python 3.10 或更新版本。高斯示例额外依赖 NumPy。

```bash
python -m pip install -r requirements.txt numpy
python main.py autoresearch run --task examples/autoresearch/gaussian/task.yaml --out .research/gaussian --seed 11 --trials 18 --seconds 240
python main.py autoresearch holdout --task examples/autoresearch/gaussian/task.yaml --out .research/gaussian
python main.py autoresearch verify --task examples/autoresearch/gaussian/task.yaml --out .research/gaussian
```

三个命令分别完成搜索、留出测量和证据复核。首次搜索测量基线并计入候选预算。中断后重新运行相同命令，会沿用原始截止时间和已持久化的测量。评测器应允许按候选和案例重复调用，进程中断时尚未归档的测量可能重试。变更任务或预算时使用新输出目录。

## 候选如何晋级

- `iterative` 优先改变当前最佳候选的一个参数，单坐标邻域耗尽后探索其余组合。`evolution` 从开发表现较好的候选中选父代，再组合和变异。`random` 采样尚未评估的组合。
- 默认的 `adaptive` 从单轨迭代开始。连续两次未晋级后扩大搜索，连续两次演化尝试未晋级后尝试独立候选。近期成功、失败及其开发反馈构成下一轮模型提案的上下文。
- 一个候选必须在每个开发案例上满足硬约束，并改善开发均值，才进入独立验证。验证均值必须至少持平。每例允许的退化量由 `max_case_regression` 指定，同时参照上一位胜者和首个通过验证的候选。
- `--warm-start path/to/candidate.json` 可迁移兼容任务中的参数和源文件。框架在新任务中重新测量，再决定它能否晋级。
- 留出评测只在本次搜索封存后测量基线和最终候选。两者相同时复用一次测量。对于只提供公开分数的外部平台，可以只声明 `development`。此时运行记录会标出开发集选型，私有分数由外部平台计算。

## 模型提案与程序编辑

参数任务默认使用本地离散搜索，可用 `--proposer model` 让模型从尚未评估的候选中选择下一次实验。模型选择无效时，框架会尝试候选列表中的首项，并将来源记录为 `discrete_fallback`。超出模型输出长度的回复会留下失败记录，框架按剩余预算继续实验。连接错误保留断点。

含 `editable_files` 的任务默认调用项目配置的模型。单文件纯源码任务让模型直接返回新源码。多文件任务使用 JSON 提交相对父代的替换内容。未修改文件继承父代内容。候选以内容哈希保存，项目中的初始源文件可供后续运行复用。

```bash
python main.py --config configs/default.yaml autoresearch run --task examples/autoresearch/gaussian/program.yaml --out .research/rank-program --trials 8 --seconds 480
```

此示例允许模型修改高斯保留优先级公式。可信评测器解析算术表达式，并用同一个编码器和渲染器测量结果。其他源码任务可以通过评测适配器把候选提交到其原生隔离环境。

## 评测器接口和归档

在任务 YAML 中声明指标名、优化方向、每例约束、参数取值或可编辑文件，以及评测用的命令数组。开发、验证和留出案例标识必须互不重合。实验设计者负责确保底层样本独立。相对路径以任务文件所在目录为准。`inputs` 可列出评测器的其他依赖文件，用于任务指纹。

框架向任务的评测命令追加 `--candidate <JSON 路径> --cases <案例标识…>`。候选 JSON 包含 `parameters` 和 `files`。评测器从候选运行结果给出数值，每个案例都须包含目标指标及全部约束指标。下面是一条可解析的标准输出。

```text
HARNESS_METRICS={"scene1":{"psnr_db":35.8,"encoded_bytes":996}}
```

非零退出、超时、缺失指标或超出约束都会阻止晋级。命令由任务配置指定。要运行通用生成代码，应让适配器调用任务提供的沙箱或独立评分服务。示例适配器只接受固定压缩器参数或受限算术表达式。

`search.json` 记录预算、模型、父代、策略和逐轮决策。`candidates/` 保存候选快照，`logs/` 保存完整进程输出，`holdout.json` 保存封存后的基线与最终候选测量。`verify` 重新解析原始日志、检查大小与 SHA-256，并据此复核晋级决策。此复核检验归档内部的一致性。

## 本地对照实验

四种策略各运行三个预设搜索种子（11、23、37），每次最多 18 个候选、240 秒。每个任务有三个开发案例、三个晋级验证案例和三个留出案例。对照使用离散参数提案。先完成全部搜索，再在相同留出案例上测量各自选中的候选。下表是三个搜索种子的均值。

| 留出指标 | 初始配置 | 随机 | 单轨迭代 | 演化 | 自适应 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 合成高斯场景 PSNR，dB，越高越好 | 34.448 | 39.062 | 34.567 | 39.339 | 39.566 |
| enwik8，bit/byte，越低越好 | 2.982 | 2.617 | 2.617 | 2.617 | 2.617 |

高斯任务使用三类合成几何、各向同性高斯和视角无关颜色。评测器将码流解码后，从三个视角渲染并计算 PSNR，同时逐场景检查 1,024 字节上限。它覆盖 PPT 中的码率约束、排序和跨场景验证，真实 3DGS 数据集及球谐外观需要另外评估。

文本任务使用 enwik8 原始语料中互不重叠的 128 KiB 区块。指标计入编码器选择和布局标记所占字节，解码必须逐字节还原。全量语料为 100,000,000 字节，评测器校验其 SHA-256。将原始文件的路径设置为环境变量 `ENWIK8_PATH` 后，可复跑两项对照。[enwik8 数据来源](https://mattmahoney.net/dc/textdata.html)

```bash
python -m experiments.autoresearch_comparison --out .research/comparison
```

搜索种子改变候选提议顺序。三次运行共用同一组留出案例，均值反映搜索随机性，无法估计跨数据集的总体提升。每种策略的评测调用次数和耗时可在[逐次实验记录](../experiments/results/autoresearch_local.json)中核对。

### 模型实跑与全文件复核

使用 llama.cpp b13170 在 CPU 上运行 Qwen2.5-Coder-Instruct（Q4_K_M），每次 8 个候选、480 秒上限。0.5B 模型使用候选列表后，七次提案均选择了不同参数，独立留出集得到 2.617 bit/byte。早期自由 JSON 接口的七次提案全部无效或重复，保留了 2.982 bit/byte 的基线。四种离散搜索也达到了 2.617，这组数据尚不能证明模型提案比离散搜索更好。[0.5B 模型](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF)

在同一编码器上直接改写高斯排序公式时，0.5B 与 1.5B 模型均保留了 34.448 dB 的初始方案。1.5B 运行出现输出截断，修复了该失败路径后，使用原有截止时间和候选预算恢复，最终仍未产生可通过开发评测的新公式。[1.5B 模型](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF)

另将区块实验选出的编码器一次性用于整个 100,000,000 字节的 enwik8 文件。以下三种码流均逐字节还原成功，大小都包括相同格式的两字节头。整文件包含前面使用的区块，这项检查衡量从短区块到长文件的迁移。

| 整文件配置 | 编码字节数 | bit/byte |
| --- | ---: | ---: |
| 初始 zlib，级别 6 | 36,548,923 | 2.924 |
| 搜索选出的 bz2，级别 9 | 29,008,760 | 2.321 |
| 本地 XZ 对照，预设 6 | 26,375,766 | 2.110 |

在短区块上选型降低了整文件大小，但 XZ 对照仍少用 2,632,994 字节。各项原始分数、码流哈希和模型试验记录见[本地实测数据](../experiments/results/autoresearch_local.json)。

## Autoresearch Bench 计分

Emulated 的主榜使用四小时实验。每次运行使用主办方确定的最终成绩，设有私有集的任务采用该次运行的最佳私有分。先按对应评分板的冻结除数归一化，再在任务内平均运行分数，最后对任务等权平均。公开榜首为 Claude Opus 5 / Claude Code，显示分数 1.39。[官方榜单](https://www.autoresearch-bench.com/leaderboard) · [官方评分说明](https://www.autoresearch-bench.com/scoring)

拿到主办方的逐次评分结果后，可以整理成以下本地导入格式，运行 `python main.py autoresearch score grades.json`。下面的占位值需替换为实际记录。

```json
{
  "model": "<evaluated model>",
  "harness": "research-harness",
  "runs": [{
    "id": "<organizer run ID>",
    "task": "hutter",
    "board": "judge-hutter-env-rebuild",
    "campaign_hours": 4,
    "qa_passed": true,
    "graded_final": null
  }]
}
```

复算器使用 2026-09-02 冻结表的公开精度，剔除其他时长和 QA 失败的运行，列出缺少的评分板。`covered_tasks_mean` 是已覆盖任务的等权均值。`full_coverage_mean` 要求完整覆盖该表的 20 个任务和 21 个评分板。最终排名以主办方发布为准。

截至 2026-12-12，主办方公开仓库的 `main` 只有 README，本次没有取得官方参评环境或私有评分。上面的高斯结果和 enwik8 区块结果使用各自的本地物理量，不计入官方归一化分数。[已核对的官方仓库版本](https://github.com/Emulated-Labs/autoresearch-bench/tree/84e07d5f01f042fe6e0a9b420967d0db12aca133)
