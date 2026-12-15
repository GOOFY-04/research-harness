# 科研智能体评测

框架把本地对话接到不同评测的代理接口。任务准备、验收和计分仍由各评测工具负责。开发集可以用来改算法，只有主办方认可的评测才可以用来报告排名。

## 运行条件

使用独立的 Linux 或 WSL 环境，在仓库根目录安装 `requirements.txt` 和任务所需的计算库。工作区运行器需要系统提供 `bwrap`，并允许当前用户创建用户命名空间。Inspect 和 Harbor 的依赖分别装在对应评测的环境中。准备一个独立的私有目录并将它的绝对路径设置为 `HARNESS_CONVERSATION_DIR`。

```bash
export HARNESS_CONVERSATION_DIR="$(mktemp -d)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python main.py --config configs/conversation.yaml benchmark \
  --suite asi --workspace "$AGENT_WORKSPACE" --seconds 7200 --steps 50
```

`AGENT_WORKSPACE` 要指向评测工具为代理准备的独立目录。不要传入任务仓库、含评分器的实例目录、个人目录或对话队列。程序使用只读的运行时和数据目录、可写的任务目录、独立的临时文件系统及网络命名空间。默认不提供 GPU。运行自己信任的评测环境，并在外层限制资源。宿主机目录检查无法识别所有可能的私有材料，运行前仍应保证工作区只含允许代理使用的内容。

每轮请求产生一个临时文件。对话助手在拥有同一文件系统访问权限时，用以下命令读出请求，并发送自己根据本轮上下文生成的回复。两个终端需要使用相同的队列目录。

```bash
python -m harness.core.conversation pending
python -m harness.core.conversation read "$REQUEST_ID"
python -m harness.core.conversation reply "$REQUEST_ID" < response.txt
```

`response.txt` 只包含给当前请求的答复。对工作区任务，每次答复是一段带 Python 围栏的程序，完成时单独一行写 `FINISH` 并附简短总结。每轮执行都从新进程开始，文件跨轮保留。框架要求最后一次执行成功，并检查约定的交付物。队列中的请求到期或收到回复后会清理，应用异常退出时可能留下文件。不要将请求、答复、私有数据或原始评测日志提交到公共仓库。

该模式需要对话助手持续参与，不会启动新的聊天会话，也无法提供由模型供应商签发的身份、用量或成本记录。`current-conversation` 是本地标签。配置不会调用付费 API。外部评测工具可能另有裁判或检索服务，启用前单独检查其费用和权限。

在工作区命令中加入 `--verify` 可以增加一次交付检查。首次 `FINISH` 且文件齐备后，代理会收到重新读取产物、核对约束、独立计算误差的要求。它必须再次成功执行 Python 并通过文件检查才能结束。整个过程共用原有时间和轮次，至少需要四轮。该功能能检查执行状态，检查内容是否充分仍需结合测试和上游评分判断。

## 各评测的入口

工作区有额外的交付要求时，可重复使用 `--require-output`。例如 `--suite ai4sci --require-output submission/submission.json --require-output submission/methods.md` 会在结束前检查这两份文件，并保留上游工作区已有的交付条件。文件检查可与 `--verify` 一起运行。

| 评测 | 代理接口 | 本地验证范围 |
| --- | --- | --- |
| [ASI-Bench](https://github.com/apexin-ai/ASI-Bench) | `--suite asi`，读取 `prompt.md` 和 `task_info.json` | 公开 seed31415 的上游本地评分器。部分题目另需 Docker |
| [AstaBench](https://github.com/allenai/asta-bench) | 导入 `harness.benchmarks.asta`，在 Inspect 中使用 `research_harness()` 和 `conversation/current-conversation` | DS-1000 与 CORE-Bench 公开样本，转发可见文本、工具调用和内联 PNG/JPEG |
| [ResearchGym](https://github.com/Anikethh/ResearchGym) | `--suite researchgym`，读取 `task_description.md` | 在准备好的工作区写代码和检查日志。GPU 训练单独运行，需用任务原有的分数汇总程序 |
| [ResearchClawBench](https://github.com/InternScience/ResearchClawBench) | `--suite researchclaw --workspace <WORKSPACE>`，由 TaskRunner 替换占位符 | 检查报告及相对路径引用的 PNG。学术质量分另需独立裁判 |
| [AI4Sci-Bench](https://github.com/scaleapi/ai4sci-benchmark-public) | Harbor 导入 `harness.benchmarks.harbor:ResearchHarness`，传入绝对路径参数 `config_path` | `--suite ai4sci` 也可在公开工作区验证交付格式。运行验证器需要获准的评分数据 |

ResearchClawBench 的多模态原型可以使用 `harness.benchmarks.visual_autoregression.VisualAutoregressor`。一个因果 Transformer 预测文本和图像块的码本索引。理解任务可传入已观测的连续图像块，生成时只使用此前生成的离散索引。若提供 `visual_grid`，观测分支会用二维卷积处理灰度图像块。此模块需要 PyTorch。

ResearchClawBench 在结束前会检查报告引用的 PNG 文件签名、首尾数据块、图像数据块和各块的 CRC。结构检查不解码像素，无法判断坐标、图例和图像内容是否正确。启用 `--verify` 后，复核提示会提醒智能体核对输入坐标与响应值是否一一对应，说明模拟数据的来源，并按外推组分别检查误差。

## 在本机运行 AstaBench 的 DS-1000 验证集

本地入口仅选择 AstaBench 验证 ID，使用其格式要求和 Inspect Evals 的评分器。公开的 [DS-1000](https://huggingface.co/datasets/xlangai/DS-1000) 原始 JSONL 同时含有测试程序和参考答案，必须留在评测端。不要把整个文件放入对话或共享代理工作区。

用独立环境安装本仓库依赖、`inspect-ai==0.3.114` 以及上游所需依赖。将 `ASTA` 指向包含 `inspect_evals` 子模块的 [AstaBench](https://github.com/allenai/asta-bench/tree/5c844b7451e3a98cd0df71ea626bb217803d2bed) 检出目录，将 `RECORDS` 指向原始 JSONL。预先准备镜像，确保对话目录与输出目录均仅授权给本机评测人员。

```bash
export PYTHONPATH="$PWD:$ASTA/inspect_evals/src${PYTHONPATH:+:$PYTHONPATH}"
export HARNESS_DS1000_IMAGE=rh-ds1000:py310
docker build -t "$HARNESS_DS1000_IMAGE" "$ASTA/inspect_evals/src/inspect_evals/ds1000"
python -m harness.benchmarks.ds1000 --asta "$ASTA" --records "$RECORDS" \
  --out "$PRIVATE_DIR/first" --parallel 4
python -m harness.benchmarks.ds1000 --asta "$ASTA" --records "$RECORDS" \
  --out "$PRIVATE_DIR/revised" --replay "$PRIVATE_DIR/first/answers.json" --retry-errors
```

每题在新的断网 Docker 容器中执行，禁用运行时拉取镜像。通过 `--start` 与 `--stop` 可选择按原始文件顺序排列的验证样本，起点从 0 开始，终点不包含在内。每次运行须指定新目录。`answers.json`、Inspect 日志和原始数据均应保密。`scores.json` 包含每题对错、复用标志、答案集合摘要及汇总数值。

`--replay` 按 ID 和提示词摘要匹配已有答案，并对所选样本重新执行评分。新增的题目仍会请求对话回答。加上 `--retry-errors` 后，运行器先检查相邻 `scores.json` 的来源和答案摘要，再把失败题目的上次回答交给对话修订。请分开报告首轮、复用、修订和独立任务成绩。重复修订的验证集成绩无法用于推断官方全套得分。

只剩少数错题时，可以先用 `--failed-only` 从基线中按原顺序选出错题。只要修订文件中的答案都已通过，就可以用 `--apply-fixes` 替换完整基线中对应的错题，重新执行所有验证样本。未被替换的旧答案也会重新计分，基线文件保持不变。

```bash
python -m harness.benchmarks.ds1000 --asta "$ASTA" --records "$RECORDS" \
  --out "$PRIVATE_DIR/fixes" --replay "$PRIVATE_DIR/first/answers.json" --failed-only
python -m harness.benchmarks.ds1000 --asta "$ASTA" --records "$RECORDS" \
  --out "$PRIVATE_DIR/recheck" --replay "$PRIVATE_DIR/first/answers.json" \
  --apply-fixes "$PRIVATE_DIR/fixes/answers.json"
```

这两个选项均需 `--replay`，不能与切片或 `--retry-errors` 同用。每份答案必须有配对的本地验证报告，且题目 ID、提示摘要和答案摘要一致。若基线没有错题，`--failed-only` 会在启动容器前退出。若修订文件中含有此前已经通过的题，或基线未覆盖完整验证集，`--apply-fixes` 会拒绝合并。运行报告的 `scope` 区分单独修订、全量复核及切片，`validation_count` 记录完整集合的大小，`count` 只统计本次实际执行的样本。

## 复核 AstaBench 的 CORE-Bench Hard 公开实验

Inspect 消息中的内联 PNG/JPEG 会随对话请求生成临时文件。`read` 输出里的 `messages[].images[].path` 相对于对话队列目录，附带 SHA-256 和文件大小。读取图片后按原流程回复，请求完成或到期时中继会清理附件。单图上限为 4 MiB，每个请求最多 8 个附件和 8 MiB，优先传递最近消息中的图片。超出限额或只有外部地址的图片计入 `omitted_images`。

[AstaBench 的适配器](https://github.com/allenai/asta-bench/blob/main/astabench/evals/inspect_eval_wrappers/core_bench.py) 用 [CORE-Bench 的训练集](https://huggingface.co/datasets/siegelz/core-bench/tree/main) 做验证。这里固定未加密的 `core_train.json`，共 45 个公开任务。在 Inspect 环境中提供实际参与的任务 ID 和完整日志，每个任务恰好出现一次。

```bash
python -m harness.benchmarks.core_bench core_train.json logs/*.eval \
    --capsule capsule-6460826 --capsule capsule-4098236 --capsule capsule-2011424 \
    --predictions private_reports
```

只传入对应批次的日志。省略 `--predictions` 时检查 Inspect 的任务、Hard 提示、公共评分元数据、工具记录、逐题计数与整题判定。指定该参数时在装有 Inspect Evals 及其 CORE-Bench 依赖的环境中额外调用原生 `evaluate_results`，将按任务 ID 保存的 `private_reports/capsule-XXXXXXX.json` 逐份重评。仅在两次评分一致时输出汇总。库接口 `audit_logs` 也可以通过 `evaluate_results` 参数接收已加载的上游评分函数。

报告分开统计完整通过的任务数和答对的问题数。它不输出问题、答案或工具正文。分母只覆盖声明的任务，不能从自选样本推断官方完整成绩。日志审计本身无法证明隔离程度、依赖兼容性、代码未改动或无人干预。运行 Hard 任务时应把原始结果和整个评分文件留在智能体工作区外，并另行保留复现过程中对环境和路径所做的调整。

## 按开发集成绩修改算法

在 ASI-Bench 的运行环境中，将下列命令作为上游本地运行器的 `--agent-cmd` 参数。使用绝对路径，并让上游替换 `{workspace}`。初次运行省略 `--development`。如果 ASI 运行器直接在宿主机启动此命令，只有代理生成的 Python 在 bubblewrap 中执行。这个自定义命令模式仅用于开发验证。

```text
/python /repo/main.py --config /repo/configs/conversation.yaml benchmark --suite asi --workspace {workspace} --development /old/local_score_seed31415.json /instances
```

先用上游 `asibench score --repo seed31415` 对原始结果计分，将成绩报告与旁边的候选产物目录一起保存。传给 `--development` 的第二个参数是公开实例集合的根目录。框架仅接受一条匹配的有效成绩，核对匿名任务标识、提示层级、提示文本和可见输入文件的 SHA-256。只把分项分数和先前提交的 Python 源码交给代理。输入不匹配、评分器崩溃或有多个候选时会拒绝复用。勿把此选项用在正式评测上。

复测需要新的工作区和输出目录，保持任务、尝试编号、环境和预算一致。完成两次上游评分后执行下列命令。

```bash
python -m harness.benchmarks.feedback \
  old/local_score_seed31415.json new/local_score_seed31415.json
```

比较器按实例、提示层级和尝试编号配对。缺失、未计分或分数尺度不同的记录会进入 `excluded`，此时总差值为空。如果顶层显示完成，但子项标明裁判不可用或评分器内部错误，该记录同样会被排除在自动比较和开发反馈之外。有效的零分会保留。只有全部配对且每项都未下降、合计有提升时，`improved_without_regression` 才为真。这项比较不验证硬件、运行预算或评测版本，也不证明能在新任务上泛化。正式保留改动前还需要固定条件的独立复测。

### 在多轮开发中选择基线

某些任务仅收集 CSV 和数组文件，上一轮提交中没有可供修订的源码。指定 `--candidate-store` 可以把生成全套产物的 Python 代码保存在独立私有目录。请在第一次运行时启用，并在后续开发轮次中使用同一目录。只在公开开发任务中使用此选项。

```bash
python main.py --config configs/conversation.yaml benchmark --suite asi \
  --workspace "$AGENT_WORKSPACE" --verify \
  --candidate-store "$PRIVATE_DIR/candidates" \
  --development "$RUN_A/local_score_seed31415.json" "$INSTANCES" \
  --challenger "$RUN_B/local_score_seed31415.json" \
  --challenger "$RUN_C/local_score_seed31415.json"
```

此例依次比较 B、C 与当前保留的整组结果。每次改用新基线都要求所有配对项无退步且总分上升，平分时保留现有版本。任务集合、提示层级、尝试编号或计分尺度不匹配时停止比较。运行日志中的 `development_decisions` 记录各轮总分差、退步项数和选择决定。比较基于报告内的成绩，请自行确保两轮使用相同预算和环境。代理可以看到选中版本的分项得分及部分汇总指标，例如查准率、召回率和 AUPRC。

候选目录应位于代理工作区和 Python 运行时之外，并对其他用户保密。只有不收集 Python 文件的任务才会启用代码记录。生成代码需在一个成功执行的代码块内写出全部指定文件，大小上限为 60,000 字节。后续只读检查不会覆盖代码，局部改写会使该记录失效。运行日志中的 `candidate_saved` 表明本轮是否成功记录。资料可能含有模型构造的敏感内容，请勿提交到仓库。

再次使用 `--development` 时，框架核对匿名任务标识、提示层级、提示原文、可见数据和已收集的产物摘要。匹配后只把旧代码作为文本提供给对话。没有匹配记录时仍可使用分数反馈。摘要用于排查误配，无法证明记录来源可信。上游若重新编码 CSV 或数组，文件摘要可能发生变化。

## 用 ASI-Bench 原生 Docker 沙箱做单轮实验

上游自定义命令无法选择 `--sandbox os`。需要记录 Docker 执行环境时，可使用上游 `direct_llm` 适配器。它每题只发送一次提示，直接执行对话给出的 Python 程序。这里没有多轮工具调用、`--verify` 或开发集反馈。上游在主机端调用本地回环接口，容器内仅运行候选程序。

在安装 ASI-Bench CLI 的 Linux Python 环境里运行以下命令。先启动 Docker，准备上游任务镜像并设置前述 `HARNESS_CONVERSATION_DIR`。用同一数据版本准备实例，在另一个终端按前述方式读取请求并逐一回复。每次回复仅提供一个 Python 围栏代码块。这条路径不需要 `FINISH`。

```bash
python -m harness.benchmarks.asi_direct \
  --instances-dir "$INSTANCES" --tasks-dir "$ASI_REPO/tasks" \
  --task computer_science.euclidean_tsp_tour_optimization \
  --task computer_science.max3sat_assignment_optimization \
  --prompt-level b4 --output-dir "$NEW_RUN" --timeout 600
```

如果 Docker 容器无法连接包索引，可以预先下载与基础镜像 Python 版本和架构匹配的 wheel，放在同一目录。先加载上游基础镜像，再离线构建指定任务的依赖层。命令检查镜像内安装的版本，并输出镜像和 wheel 的 SHA-256。

```bash
python -m harness.benchmarks.asi_offline \
  --tasks-dir "$ASI_REPO/tasks" --wheelhouse "$WHEELS" \
  --task electrical_engineering.lossy_tline_skin \
  --task physics.lid_driven_cavity_flow
```

每个 `--task` 选择一个实例和一个提示层级。请使用全新目录。命令启动仅监听 127.0.0.1 的临时端口，将一次性凭证作为环境变量传给本地子进程。只接受限定次数的纯文本请求。上游元数据中的 `openai/` 前缀指定传输协议。模型名 `current-conversation` 是本地标签，无法核实供应商模型身份或用量。上游记录的零 token 或零费用表示缺少计量数据。容器内的代码无外部网络出口。结束时程序检查每题的执行状态、单次非空回答、Docker 镜像摘要和网络隔离记录。

该命令只生成结果，未提供联网提交功能。公开 `seed31415` 使用前述本地评分器。对 `seed42`，可以另外运行下列上游命令生成本地待审文件。包内含求解器代码及运行元数据，需妥善保管。成功打包只能确认通过本地格式检查。正式参评资格、账户认证和私有评分见 [上游提交说明](https://asibench.apexin.ai/docs/submission/)。

```bash
asibench submit --results-dir "$NEW_RUN" --no-upload \
  --benchmark-repo Apexintelligence-AI/ASI-Bench-seed42 \
  --output "$PRIVATE_DIR/seed42.tar.gz" \
  --note "Supervised local conversation relay. Provider identity and usage unverified."
```

### 保留任务要求的图表

在本地 `asi_direct` 命令里加 `--collect-figures`，可以把任务声明为 `type: figure` 的文件随其他产物交给评分器。在本次使用的上游版本中，单轮适配器只收集代码和 `data` 类型的文件。即使绘图成功，漏交图表也会使必交文件检查失败。

该选项在单独的运行进程内使用 `FigureAdapter` 扩展单轮适配器。只收集工作目录内已存在的普通文件，拒绝链接、越界路径和未声明的额外图表。缺图时仍由上游按原规则扣分。原项目文件、题面、访问限制和评分器均保持原状。输出记录中包含 `collect_declared_figures` 标志，跨种子比较要求两次设置一致。此扩展仅用于本地实验，正式参评前须核对主办方要求。

在 seed31415 的 B4 开发复测中，仅更改文件收集方式，激光雷达标定题从缺图导致的 0 分恢复到 87.59 分。相同程序的子集审计题恢复到 100 分。两者都属于交付修复。

如果任务还声明了 Markdown、图像或结论等其他产物，使用 `--collect-artifacts`。原运行器处理代码和数据，扩展收集工作区内声明的其他普通文件。此模式与 `--collect-figures` 互斥，运行记录使用 `ArtifactAdapter` 和 `collect_declared_artifacts`。复核两套种子时应保持此设置一致。

### 本机 rootless Docker 的写入权限

若在 Linux 或 WSL 使用本机 rootless Docker，上游传入的 `--user` 可能映射为宿主机的另一个 UID。只生成源码的题目可能正常，写入数组或表格时却会触发 `PermissionError`。可以在 `asi_direct` 命令中追加 `--rootless-pidfile "$PIDFILE"`，其中 `PIDFILE` 指向当前守护进程的 PID 文件。

该选项要求 `DOCKER_HOST` 为本地 Unix 套接字，未设 `DOCKER_CONTEXT`，且守护进程使用显式的 `--rootless --host=... --pidfile=...` 参数。工具从对应进程的 `uid_map` 读取映射，使用 `setfacl` 为本次运行在主目录下单独创建的临时目录设置默认访问权限。子进程结束时清理该目录。输入数据目录、结果目录和评测器的容器参数均保持原状。

### 断网运行公开评分器

Linux 或 WSL 中可以通过 bubblewrap 在独立网络命名空间里运行上游公开评分器。

```bash
python -m harness.benchmarks.asi_score \
  --results-dir "$PUBLIC_RUN" --instances-dir "$PUBLIC_INSTANCES" \
  --tasks-dir "$ASI_ROOT/tasks" --parallel 2
```

运行器清空子进程环境，只读挂载运行产物、公开输入和本地评分代码。上游评分结果先写入独立临时目录，再发布为 `local_score_seed31415.json`。上游返回错误时，若报告已生成，仍保留报告并传回错误退出码。原任务中依赖远程裁判的项目可能缺少分数，汇总时应查看评分状态。

### 复核两个种子的同一份程序

公开开发完成后，可对另一组实例提交同一程序，直接由上游运行器计算新输入的产物。保留两个原始运行目录和公开报告，在本机运行下列检查。

```bash
python -m harness.benchmarks.asi_transfer "$SCORED_31415" "$RUN_42"
```

每个目录应只包含同一组任务，每题一个提示层级和一次尝试。检查器要求两次运行均通过 `asi_direct` 的 Docker 和网络记录检查，核对公开报告的任务、相对结果路径和计分状态。它逐文件重算长度及 SHA-256，要求两次的镜像、产物文件名集合和唯一顶层 Python 程序一致。新输入通常会产生不同的数值文件，故分别与各自的运行清单核对。检查器不执行产物，也不读取答案目录。

若某道题的子项裁判不可用，默认核验会报错。需要查清已经生成的文件是否完整时，可在 `python -m harness.benchmarks.asi_transfer` 命令末尾加 `--report-incomplete`。程序仍会逐题检查任务集合、文件清单、镜像、收集方式和程序摘要。缺少有效评分的任务列在 `incomplete_public_tasks` 中，对应分数和满分字段均为 `null`。不能将这类记录按零分或满分纳入平均，也不能把其余任务的均值称作整组成绩。

通过强制检查但评分未完成时，`public_components` 按上游顺序列出各项的序号、名称、可用状态和原始分值。同名项目分别保留。裁判不可用时，即使上游填了占位零分，记录中该项的 `score` 也为 `null`。含有失效子裁判的整项均作缺失处理。此列表用于排查问题，不能将可用项重新折算成总分。强制检查未通过时列表留空。

对于评分完整的积雪任务，开发反馈还会报告各层厚度、密度、冰量、液态水量和温度的归一化误差。温度误差需要结合评分器的尺度解释。

输出只含公开开发分数和本地记录，`seed42_score` 和供应商用量保持为空。文件摘要不能证明成绩的真实性、提示内容一致、首次作答、模型身份或参评资格。若任务要求不同文件或多文件程序，应按该任务的提交协议另行检查。

## 分离不规则观测中的周期信号

`harness.benchmarks.periodic.separate_periods` 需要 NumPy 和 SciPy。输入一维观测时间、形状为 `(通道数, 观测数)` 的观测矩阵以及同形状的标准差。第一个通道包含待估信号和背景，其余通道用于估计背景。每个通道的背景分量可有不同的相位、振幅和常数项。背景基频与一阶谐波在所有通道中共享频率。

```python
from harness.benchmarks.periodic import separate_periods

fit = separate_periods(times - epoch, values, errors, min_period=2, min_background_period=4)
forecast = fit.forecast(future_times - epoch)
```

时间与最短周期使用同一单位。频率搜索保留多个局部极小值，再联合优化主通道与辅助通道。可设置 `amplitude_prior`，在比较候选频率时限制前景系数相对于主通道标准差的大小。未检测到前景时，预测为零。模型选择使用启发式惩罚，无法给出天体发现的统计显著性。

周期接近背景或其谐波时，拟合残差较小仍可能出现较大的远期相位误差。对 ASI 的行星活动分离任务，开发反馈会分别给出观测拟合、预测、参数和背景分解的公开汇总分数，不包含逐例目标。

## 复核 ResearchGym 时间序列解释实验

如需从分类器直接生成候选排序，可使用下列接口。它只依赖输入和模型预测，无需测试标签。

```python
from harness.benchmarks.interventions import rank_interventions
from harness.benchmarks.cpd import deletion_curves

model.eval()
importance = rank_interventions(model, x, fraction=0.1, batch_size=32)
measurement = deletion_curves(model, x, importance, fraction=0.1)
```

每轮根据当前领先类别与次高类别之间的 logit 差，估计各位置对分类结果的正负贡献。默认在前 16 步对 4 个候选位置逐个实际替换，比较替换前后的类别差，兼顾均值和置零两条路径。后续按组更新梯度以降低开销。设置 `checks=0` 可单独测试梯度排序。分类器需可微，各样本之间相互独立。不要在 `torch.inference_mode()` 下计算排序。对 cuDNN 循环网络，可在关闭 cuDNN 的上下文中计算梯度，或在确认单层循环模块没有 dropout 后只给该模块打开训练模式，保持其他层处于评估模式。该方法衡量预测对干预的敏感度，不能据此推断因果关系。

`harness.benchmarks.cpd.deletion_curves(model, x, importance)` 接受处于评估模式的分类器、测试数据和重要性张量。分类器输出 logits，两个张量的形状均为 `[样本, 时间, 特征]`。函数用同一个排名分别做时间均值替换和置零。每次替换一个新位置，对相邻两次预测的类别概率求绝对差，再对类别和样本取平均。把前 10% 位置的增量相加即为 CPD，越高越好。函数按样本和步骤分块计算，调用时才需要 PyTorch。

每个方法、数据集和折次保存一份 JSON。以下代码中的摘要均为小写 SHA-256。相同训练集和测试集应使用相同的序列化方式计算摘要。分类器与数据摘要由实验脚本记录，复核程序无法替代对原始数据和模型的检查。

```python
from harness.benchmarks.cpd import deletion_curves
from harness.core.io import atomic_json

row = dict(dataset=dataset, fold=fold, method=method, seed=42, epochs=100,
           fraction=0.1, n_test=len(x), accuracy=clean_accuracy,
           model_sha256=model_hash, train_sha256=train_hash, test_sha256=test_hash,
           scorer_sha256=scorer_hash, explainer_sha256=explainer_hash)
row.update(deletion_curves(model.eval(), x, importance))
atomic_json(curves_dir / f"{dataset}_{fold}_{method}.json", row)
```

默认要求 `pam`、`boiler`、`epilepsy`、`wafer`、`freezer` 各有第 0 至 4 折。复核器会拒绝重复训练划分、缺折、两组分类器不匹配、种子或脚本版本混用、增量超出概率范围等情况。Wafer 和 Freezer 的五折共享测试样本，标准误只描述折间波动。可用 `--dataset wafer` 单独调试，单项运行不产生整表通过结论。

```bash
python -m harness.benchmarks.attribution curves ig directional --export paired_logs
python grading/grade.py --logs paired_logs --table real --real-explainer ig --no-markdown --json-out ig.json
python grading/grade.py --logs paired_logs --table real --real-explainer directional --no-markdown --json-out directional.json
```

后两条命令在上游任务目录中运行。导出路径必须是新目录，并避免路径中出现数据集名称，上游按整条路径匹配数据集。两个方法分别调用上游评分器，以免把基线和候选合并平均。仅导出实际测得的 CPD、前 50 步 CPD 和曲线下面积，不填补未测指标。

下一轮可在 `main.py benchmark --suite researchgym` 中加上 `--attribution-feedback curves ig directional`。框架先检查完整的五折对照，再把十列配对差、标准误和退步折数按增幅从低到高提供给智能体。反馈只使用本地开发结果。使用同一批数据修改方法后，需另行独立验证。这里的真实数据表不含两个合成任务，也不代表官方排名。

### 本地开发对照

在 [ResearchGym 0adc08e 的时间序列任务](https://github.com/Anikethh/ResearchGym/tree/0adc08e93754b606d8a76055ed2f1c9574504312/tasks/test/time-series-explanation) 上，用相同的 25 个 GRU 模型对比积分梯度（IG）和上述候选排序。每组 5 折，种子 42，每折 100 轮，替换 10% 的位置。训练使用本地 PyTorch 循环和上游分类器，IG 使用 50 点高斯求积。上游 `grading/grade.sh` 汇总原生 CSV，框架独立重算均值和标准误。结果保留 4 位小数。

| 数据集 | IG 均值替换 | 候选均值替换 | IG 置零 | 候选置零 |
| --- | ---: | ---: | ---: | ---: |
| PAM | 0.4492 | 0.5717 | 0.6091 | 0.8286 |
| Boiler | 0.7639 | 2.4718 | 0.7541 | 3.2827 |
| Epilepsy | 0.0521 | 0.0573 | 0.0539 | 0.0586 |
| Wafer | 0.4777 | 0.7535 | 0.4777 | 0.7535 |
| Freezer | 0.3945 | 0.4697 | 0.3945 | 0.4697 |

50 个配对结果中有 4 个退步，分布于 Epilepsy 和 Freezer。25 个模型上的排序均已用库接口复跑，逐折排名摘要一致。CPD 累加相邻预测的变化，因此可以大于 1。算法修改参考了同一批数据上的前一轮结果，以上为本地开发对照。

### 用训练折估计状态，复核序列中每个位置的影响

`harness.benchmarks.regimes.regime_importance` 适用于逐时间点二分类的单层单向 GRU。需要 PyTorch、NumPy 和 scikit-learn，输入为 `[样本, 时间, 特征]`，分类标签为 `[样本, 时间]`。使用每折训练数据的特征及分类标签拟合辅助模型。评测样本只传入特征。解释会用到序列中较晚的观测，适合回顾性分析，不能用于实时预测或认定因果关系。

```python
from harness.benchmarks.regimes import regime_importance

# model 是当前折已经训练好的分类器，head 对每个隐状态输出两个 logits。
model.eval()
importance = regime_importance(
    model.rnn, model.regressor, x_test, x_train[train_idx], y_train[train_idx],
)
```

- 训练折标准化后，用贝叶斯信息准则在一至三个高斯混合成分中选择状态数。用前向后向算法估计相邻时刻的状态转移概率，序列边界处重置。每个状态拟合加权逻辑回归，得到特征关联强度。
- 对每个样本的每个位置，分别用这条序列的时间均值和零替换该特征。从替换前缓存的隐状态开始，累计当前及后续合计最多八个时间点的预测概率变化。只在原序列长度内计算。
- 状态关联占 88%，两种替换各占 6%。这一权重在公开数据开发过程中选定。输出同一张重要性图用于两种替换。关联反映训练数据中的信号，不能单独说明原分类器使用了该特征。

使用同一份上游生成数据和相同的 10 个 GRU，基线为按前缀预测类别求积分梯度，保留每个前缀的最后一步。训练集每组 800 条，五折各用 640 条拟合，测试集每组 200 条。每折 50 轮，训练种子 42。使用上游生成器、分类器与指标函数，本机 PyTorch 训练循环代替 Lightning。先固定特征重要性，再使用测试集的真实特征位置计算 AUP 和 AUR。上游 `grading/grade.sh` 默认使用均值替换的 CPD，另用 `--synthetic-baseline Zeros` 检查置零结果。

| 序列来源 | 数据集 | 均值 CPD | AUP | AUR | 置零 CPD |
| --- | --- | ---: | ---: | ---: | ---: |
| 开发 | State | 0.09825 → 0.11666 | 0.94381 → 0.97787 | 0.31926 → 0.91504 | 0.16324 → 0.17084 |
| 开发 | Switch-Feature | 0.10170 → 0.12009 | 0.89743 → 0.98468 | 0.46775 → 0.92269 | 0.20567 → 0.21436 |
| 另采样 | State | 0.10111 → 0.11810 | 0.94427 → 0.97834 | 0.32095 → 0.91541 | 0.16371 → 0.17149 |
| 另采样 | Switch-Feature | 0.10737 → 0.12650 | 0.89702 → 0.98345 | 0.46842 → 0.91871 | 0.20641 → 0.21663 |

表中箭头从本地 IG 指向最终版本，各项均为五折均值。第三版只对均值替换估计后续影响，State 与 Switch-Feature 的均值 CPD 分别为 0.12068 和 0.12588，但置零 CPD 全部低于本地 IG。第四版兼顾两种替换，放弃了部分均值 CPD。额外验证固定训练数据、模型和算法，以种子 20261213 重新生成两组各 200 条测试序列，逐条排除与原数据的重复。五折共享测试样本，折间结果存在相关性。额外验证只反映同一生成分布上的表现。

开发集的 AUP 和 AUR 高于任务表中列出的最佳均值。默认 CPD 仍低于 State 的 0.163 和 Switch-Feature 的 0.196。本地 IG 的默认 CPD 也低于任务中列出的 IG，无法确认实验条件完全一致。置零分数只作为附加检验。以上是本机监督实验，没有获得 ResearchGym 官方分数。

本次使用 PyTorch 2.7.0、NumPy 1.26.4、SciPy 1.13.1 和 scikit-learn 1.5.1。可以用 `python -m pytest tests/test_regimes.py -q` 校验隐状态缓存、序列边界和特征图计算。

### 合成序列的逐步干预排序

`adaptive_regime_importance` 使用与 `regime_importance` 相同的训练折和评估模式分类器。每次移除一个坐标后，后续时间点的预测可能改变，最初的排名也会失效。这个方法在均值替换和置零两条序列上分别维护当前输入，选出下一步需要共同移除的坐标。

```python
from harness.benchmarks.regimes import adaptive_regime_importance

model.eval()
importance = adaptive_regime_importance(
    model.rnn, model.regressor, x_test, x_train[train_idx], y_train[train_idx],
    fraction=.1, horizon=8, shortlist=20,
)
```

每个候选的优先级等于训练关联强度的平方乘以两条路径的相对概率变化均值。先评估全部位置。之后每一步重新检验优先级最高的 20 个未选位置，从当前序列的隐状态出发，只重放受影响的窗口。每条路径的替换基准和归一化尺度在开始时固定。选出的前 10% 位置按移除顺序打分，其余位置按训练关联强度排序。分数是序数，不能当作概率。评分时必须使用相同的移除比例。

在相同的 10 个分类器上做三轮配对检验。每轮包括两个数据集、五折和两种替换，60 个 CPD 配对均有改善。第三组序列在确定算法后生成，生成种子为 20261214。表中数值是五折均值，从固定排序指向逐步排序。

| 样本 | 数据集 | 均值 CPD | 置零 CPD |
| --- | --- | ---: | ---: |
| 开发 | State | 0.11666 → 0.11985 | 0.17084 → 0.17382 |
| 开发 | Switch-Feature | 0.12009 → 0.12465 | 0.21436 → 0.22196 |
| 20261213 | State | 0.11810 → 0.12112 | 0.17149 → 0.17453 |
| 20261213 | Switch-Feature | 0.12650 → 0.13158 | 0.21663 → 0.22423 |
| 20261214 | State | 0.11641 → 0.11946 | 0.17134 → 0.17438 |
| 20261214 | Switch-Feature | 0.12599 → 0.13073 | 0.21881 → 0.22603 |

**排序与打分尺度的影响需要分开看。** 上游 AUP 和 AUR 会受到分数间距的影响。直接评分时二者均上升。保留每条序列原有的分值分布，仅按新顺序分配分值时，30 个配对中 AUP 下降 22 次，AUR 下降 4 次。新样本上，前 10% 位置的精度从 99.938% 降至 99.778%（State），从 99.980% 降至 99.837%（Switch-Feature）。逐步排序适用于分析连续移除特征引发的预测变化。若关注真实位置识别，建议保留原排序作为对照。两组默认 CPD 均低于任务表中给出的最高均值。

## 复核 ResearchGym 持续学习实验

用上游 `grade.py` 分别汇总两种方法的相同数据表。每次把 `--json-out` 指向对应日志目录下的 JSON 文件。每份 `.log` 只记录一次运行，包含一行 `seed: 1992` 之类的种子声明和一行 `nb_tasks: 10` 之类的阶段数声明。每个阶段依次写入 `CNN: {'total': 89.5}` 和 `Average Accuracy (CNN): 89.5`，后者使用从第一阶段至当前阶段的未舍入均值。支持 CIFAR100、CUB200、ImageNet-A 和 ImageNet-R 的上游表结构。

```bash
python -m harness.benchmarks.continual baseline/summary.json candidate/summary.json
```

复核器仅在汇总文件所在目录读取同名日志。它逐阶段重算累计均值、最终准确率 Acc 和阶段平均准确率 AAA，再核对跨种子的均值及标准误。少一阶段、种子重复、汇总数据不一致或两边的任务拆分不同都会中止比较。输出按数据集、阶段数和种子配对，差值单位为百分点。仅当每一对的 Acc 与 AAA 都没有退步并且至少有一项提升时，`improved_endpoints_without_regression` 才成立。另看 `regressed_stages` 和 `stage_deltas` 判断中途是否退步。该复核器只检查日志内容，无法确认权重、数据划分或训练过程一致。

对固定的两种方法做完整比较时，可用 `--suite` 要求四套数据、六个任务划分以及每个划分的 1992、1993、1994 三个种子。用 `--also` 添加各自的汇总文件。每一侧可用一份包含多张表的汇总，也可分开放置。缺少任一划分、重复使用同一日志或种子不匹配时会停止比较。

```bash
python -m harness.benchmarks.continual --suite \
    base/cifar100-summary.json new/cifar100-summary.json \
    --also base/cub200-summary.json new/cub200-summary.json \
    --also base/imagenet_a-summary.json new/imagenet_a-summary.json \
    --also base/imagenet_r-summary.json new/imagenet_r-summary.json
```

`splits` 列出每个划分两种方法的均值及变化。`dataset_macro_delta` 先在 ImageNet-R 内平均 5、10、20 阶段的三个变化值，再与其余三个数据集等权平均，仅供开发比较。`regressed_pairs` 统计两项指标中任一项下滑的配对数量，总计 18 对。不同版本的数据划分、去重实验和原始测试集的结果应分别报告。

## 复核 ResearchGym 状态回放实验

把各训练种子的 JSON 日志放进相应方法的目录。每侧要求三个独立训练种子、原版 Hopper-v2、Walker2d-v2 或 HalfCheetah-v2 模型、MuJoCo 2.1.0 和每种子 100,000 次环境交互。每次比较使用同一个环境。日志记录模拟器和源代码摘要、各检查点的逐回合回报，以及只在训练完成后使用的一组独立评估种子和逐回合回报。

状态输入的 DMC Cheetah-Run 使用 `category=dmc_state` 和 `environment=cheetah-run-v0`。每侧要求五个独立训练种子、MuJoCo 2.2.1 和每种子 100,000 次控制交互。每次动作持续一个 0.01 秒的模拟步，每回合最多 1,000 步。

```bash
python -m harness.benchmarks.gym_replay logs/crossq-uniform logs/crossq-balanced
```

省略第二个目录时复核单个方法。比较两种回放策略时，模拟器、学习器、预算、训练种子和每组评估种子须匹配。输出给出按种子重算的最终均值和配对差。该命令复核日志里记录的实验设计与逐回合数值，ResearchGym 的原生汇总仍由任务目录的 `grading/grade.py` 生成。

比较两种 critic 宽度时，在两个日志目录后添加 `--compare-widths`。该模式要求回放策略和其余实验条件一致，输出同时记录两侧的宽度。

在训练时保存各检查点的权重。最终评估之前，用开发回合均值选择要评估的检查点。各阶段必须使用同一组开发种子，平分时选择较早的检查点。

`python -m harness.benchmarks.gym_replay --select-checkpoint logs/seed.json`

用同一次训练同时保留末次权重和开发集选出的权重。冻结选择后，在同一组最终种子上评估两份权重。保存完整开发回合，并在所选策略的日志中记录开发检查点、策略步数和权重摘要。把同名的 `.pt` 权重文件和 JSON 日志放在同一目录。使用下列入口复核每个种子的配对成绩、检查点选择和权重摘要。

`python -m harness.benchmarks.gym_replay --compare-checkpoints logs/last logs/selected`

比较两种训练方法在新种子上的表现时，先将开发、留出和挑战种子及对照权重摘要写入 `protocol.json`。保存候选训练的完整开发记录和冻结权重摘要 `training/<seed>/frozen.json`，再将逐回合回报、步数和权重摘要写入 `evaluation/<seed>.json`。两个方法使用同样的留出种子和挑战种子。

```bash
python -m harness.benchmarks.gym_paired paired-run --control-logs original-run
```

该入口复核预先指定的种子、候选检查点的选择和评估记录绑定的权重摘要。它按训练种子重算末次及开发集所选两组权重的配对差，并统计实际执行的回合。同一个权重的重复回报必须与原记录一致。

`--control-logs` 指向包含 `last/`、`selected/` 两套原始日志和权重的目录。启用后还会核对双方的权重文件、检查点时序以及原测试种子与新种子的独立性。只提供评估记录和冻结日志时可省略该参数，输出中的 `weight_files_verified` 会标明核验范围。

加上 `--sensitivity` 可按训练种子统计胜、平、负的次数，并逐一省略一对同种子的结果，重算其余种子的平均差值。若最小值和最大值跨过零，单个训练种子的结果就足以改变平均差值的方向。这项检查只能说明结果对所选种子的敏感性。

如果采用上轮实验冻结的候选作为新对照，在新协议中登记 `control_format="frozen-candidate"` 和 `control_plan_sha256`。每个训练种子在 `control` 下的 `last`、`selected` 项都要记录步数、权重摘要和上轮同一份 `frozen.json` 的摘要。将 `--control-logs` 指向上轮实验目录。核验器会重算上轮的检查点选择，读取两轮权重，检查训练种子与开发集是否一致，拒绝重复使用上轮任一评估种子。若新协议指定了 `critic_width` 或 `updates_per_step`，每个候选的冻结日志也必须记录相同的正整数。

### 多步回放

每个并行环境单独创建一个 `harness.benchmarks.gym_returns.NStepReturns(horizon=3, gamma=0.99)`。每步调用 `add(state, action, reward, successor, terminated=terminated, truncated=truncated)`，把返回的所有样本放进回放缓冲区。更新目标为 `sample.reward + sample.discount * value(sample.successor)`，其中回报和折扣已按实际跨度计算。

在回合边界使用重置前的最后观测。到达时间限制时返回剩下的短窗口并保留后续价值折扣，真正终止时将折扣置零。两个回合的奖励不会混入同一个目标。

对于固定回合长度的 DMC 状态任务，在协议的 `sampler` 中登记 `mode="uniform-nstep"`、`horizon` 和 `gamma`，在冻结记录的 `samples.span_counts` 中按跨度记录样本数。核验器会结合交互预算与回合长度检查窗口数量。三步回放在每个 1,000 步的回合中应产生 998 个三步窗口和各一个一步、两步窗口。

## 白矮星结构反演

`harness.benchmarks.compact_star.ColdSequence` 用 NumPy 和 SciPy 积分[零温简并气体的球对称平衡方程](https://link.springer.com/article/10.1007/s13538-025-01841-7)。它假设恒星无自转，用两个独立标度拟合质量和长度，不处理高温或相对论性引力。所有半径与剖面来自同一条稳定支。

```python
from harness.benchmarks.compact_star import ColdSequence

stars = ColdSequence(surface=1e-4)
limit, scale, residuals = stars.fit(observations, fragments, minimum_limit=max(query_masses))
radii = stars.radius_at(query_masses, limit, scale)
density, enclosed = stars.predict(profile_masses[:, None] / limit, radial_grid[None, :])
```

观测矩阵每行依次是质量、半径和两项标准差。剖面矩阵每行依次是质量、相对半径、相对中心密度、包围质量占比及后两项的标准差。缺失的观测通道填 `NaN`。默认 `weight=1`，增大它会提高剖面残差的权重。通过公开开发集调整过的权重须另行验证。评分反馈只传入两项汇总误差和四项得分比例，不传参考半径或逐星标签。

## 随机顺序格点模拟

`harness.benchmarks.lattice.simulate` 支持周期边界、全活跃初态、左右不对称和奇偶调制。每轮对长度为 L 的链有放回地访问 L 次，每次访问立即更新。返回数组沿四个维度分别索引系统大小、控制参数、重复实验和时间。

```python
from harness.benchmarks.lattice import simulate

traces = simulate(task["protocol"], task["parameterization"], paired=True, independent_streams=True)
density = traces.mean(axis=2)
survival = (traces > 0).mean(axis=2)
```

`independent_streams=True` 给每次重复实验分配独立的 NumPy 子随机流。`paired=True` 让不同控制参数共用同一组随机访问和抽样。计算不确定性时应重采样整条配对轨迹。对小尺寸系统应报告吸收状态比例，若大系统仍未达到观察所需的衰减水平，不能仅凭一次斜率拟合判断普适类。

## 保留实验坐标的原始精度

某些光谱评分器按波长做精确连接。将原始 CSV 的波长列读为字符串，传入 `harness.benchmarks.decimal_grid.DecimalGrid.from_labels`。在 `grid.values` 上计算光谱，按相同顺序写出 `grid.labels`。再用字符串模式读回每个样品和偏振方向的结果，调用 `grid.check(labels)`。如果不同的十进制值会映射到同一个浮点数，构造时就会报错。

## 岩心流动阻力的跨浓度预测

`harness.benchmarks.flow_transfer.transfer_excess` 在对数通量轴上拟合相邻浓度的实测曲线。低通量端根据体相超额黏度的比值缩放，高通量端根据浓度比缩放。参数 `gate` 为每个目标通量上物理模型给出的激活程度，范围是 0 到 1。函数在对数阻力空间给实测曲线 75% 的权重，给物理模型 25%。

选择方法时分别执行整浓度留出和低浓度向高浓度外推。每折的物理参数只在可见组上拟合，整条曲线从训练数据中移除。验证浓度以内的表现无法保证更高浓度下的准确度。

## 二维自旋和畴的生长

`harness.benchmarks.coarsening` 对边长为偶数的正方形格点做周期边界下的 Glauber 更新。每一步先更新偶子格，再更新奇子格。在各自的子格上按行优先顺序为每个格点生成一次随机数。改变记录时刻不会改变轨迹。

```python
from harness.benchmarks.coarsening import RadialStatistics, evolve

stats = RadialStatistics(len(initial_state))
for step, field in evolve(initial_state, temperature, seed, [10, 100, 1000]):
    density, correlation, spectrum = stats.measure(field)
    print(step, density, correlation[0], stats.counts @ spectrum)
```

界面密度是自旋相反的相邻格点对所占比例。功率谱保留零频，按半径四舍五入分组。各组均值乘以对应模式数后求和应等于格点总数。连通相关函数去掉零频并归一化，完全一致的自旋场没有涨落，返回全零。温度涨落、有限尺寸与饱和会改变尺度估计，拟合生长指数时需要记录采用的尺度定义和时间区间。理论背景可参考 [Bray 关于相序动力学的综述](https://arxiv.org/abs/cond-mat/9501089)。

## 二维涡量输运

`harness.benchmarks.vortex.simulate` 接受单位正方形上交错网格的两组速度，形状为 `(n+1, n)` 和 `(n, n+1)`。先把初值投影为满足无穿透边界的无散度场，再输出第零帧。诊断量使用单元中心速度计算，边界处的差分将数组下标限制在有效范围内。

```python
from harness.benchmarks.vortex import simulate

curls, energy = simulate(u, v, frames=12, frame_dt=0.1, cfl=1.5, snapshots=(0, 6, 12))
```

输出分别为三张涡量场和包含初始值在内的 13 个动能值。时间表应来自当前实例的公开题面。采用 [Wang 等人的涡粒子流映射方法](https://arxiv.org/abs/2505.21946)，每个单元配置 16 个粒子，每个子步重新初始化。流函数用离散正弦变换求解，回溯半步和推进粒子及逆映射梯度均使用四阶 Runge–Kutta 方法。该实现限于二维无黏流体和固定边界。

使用 ASI-Bench 公开评分器时，如果 `task_eval.yaml` 中的形状依赖 `grid_size` 或 `n_frames`，应在运行前将对应的公开 `instance_meta.json` 放在框架的实例目录，和 `data/` 同级。上游运行器会把参数写入结果。若初次运行已经写入空参数，补齐元数据后应从原程序重新运行。模型工作区只需要题面和输入数据。

## 叶片气体交换

`harness.benchmarks.leaf_exchange.leaf_response` 按 [ASI-Bench 的公开输入约定](https://huggingface.co/datasets/Apexintelligence-AI/ASI-Bench-seed31415/tree/main/tasks/earth_science.farquhar_ballberry_photosynthesis__seed31415) 耦合 C3 或 C4 净同化与 Ball-Berry 气孔导度。气体分压以 Pa 计，温度以 K 计，输入光合有效辐射以 W/m² 计。饱和水汽压采用 [FAO 给出的温度关系式](https://www.fao.org/4/X0490E/x0490e07.htm)，并将 kPa 换算为 Pa。

```python
from harness.benchmarks.leaf_exchange import leaf_response

uptake, resistance, ci, conductance, evaluations = leaf_response(
    leaf_params, forcing_row, forcing_row["par_sun_wm2"], ci_init=15.0,
)
```

求解器从给定初值计算一次扩散压力。如果落在物理区间内，优先尝试这个值，然后二分求根。最后一项是方程求值次数。夜间仍计算呼吸通量，净同化不为正时采用截距导度。该实现假设叶温等于气温，不涉及冠层能量平衡。

### 按开发分数选定 ASI 程序

在接触迁移输入前，列出同一公开任务的全部候选。每个目录都应来自一次独立的单题运行，保留工作区、原生结果和公开评分报告。

```bash
python -m harness.benchmarks.asi_trials choice.json --trial solver run-a --trial baseline run-b
python -m harness.benchmarks.asi_trials choice.json --trial solver run-a --trial baseline run-b --transfer selected-42
```

第一条命令以独占创建方式保存所有试验的摘要，优先选择完整的最高分，平局按命令行顺序。硬门槛失败、裁判缺失或输入不一致时停止。有效的零分会保留。第二条命令按原顺序重新核对每次试验的公开输入、程序、结果和报告，再校验选定程序在迁移运行中的摘要、镜像和输出文件。记录不能独立证明输入的下载时间，运行方应另存时间和来源记录。迁移分数保留为空。

### 训练更新次数

ResearchGym 的回放实验要区分与环境交互的次数和优化器的更新次数。

ResearchGym 的 `gym_paired` 可按 `warmup_steps`、`updates_per_step`、`replay_batch_size`、`actor_every` 复核预热后均匀采样的训练量。登记完整计划后，每轮均须保留累计的 `critic_updates`、`actor_updates`、`critic_samples`，并在最终 `samples` 中保留两项更新次数、`batch` 和 `uniform`。相同交互次数下增加更新频率会增加训练开销，报告应同时给出这两个预算。

### 土柱水量守恒

`harness.benchmarks.soil_water.simulate(profile, site, rain_mm, pet_mm)` 接受逐层属性、站点参数、逐日降水和潜在蒸散量。按站点步长求解三对角线性系统，返回每天结束时的各层体积含水量、地下水位和储量，以及入渗、地表径流、净补给、基流、向下排水和实际蒸散六项日通量。土壤和含水层之间的净补给可能为负，核算总水量时只扣除径流、基流和实际蒸散。

本实现适用于未冻结的分层土柱，假定日内均匀降水、指数型根系分布和固定给水度。导水率取上层饱和值并按界面相对含水量衰减。根深尺度 0.4 米等参数在公开样例上选择，跨站点应用需重新检验。控制方程背景见 [CLM 水文过程说明](https://files.cesm.ucar.edu/models/clm/4/CLM4_Tech_Note.pdf#page=164)。

### 由能量、力和曲率观测拟合二维势能面

`surface_fit.fit` 将三组观测按各自的标准差加权。先拟合五次多项式，再逐个寻找能解释残差的局部高斯项。对每组中心和宽度，线性系数都通过最小二乘求解。`refine` 适用于选定坐标轴与局部主方向接近的情形，它将高斯项的相关系数固定为零，再剔除统计上较弱的多项式项。

```python
from harness.benchmarks.surface_fit import Surface, refine

locations, weights, residuals = refine([energy, force, curvature], origin, frame)
potential = Surface(origin, frame, locations, weights)
value, gradient, hessian = potential.evaluate(position)
```

每行依次包含编号、横纵坐标、观测分量和标准差。力取负梯度，曲率分量顺序为 xx、xy、yy。`frame` 的两列分别为纵向和横向单位向量。五折验证按各表行号模 5 分组，同一行的全部分量一起留出。对含噪观测的验证误差和对潜在曲面的估计不确定性要分开记录。

### 从散点恢复移动间断

`planar_fronts.recover(t, x, y, u)` 从强度分布的间隙区分分段常值状态，用各样本所属区间约束边界位置。可行集有界且非空时取其几何中心。默认拟合共享的 Burgers 通量系数，`coupled=False` 允许各条边界独立移动。`slice_fronts` 在给定时刻返回按 y、x 排列的场和物理坐标上的边界点、单位法向及有符号速度。

适用范围是相互平行、尚未碰撞的平直间断，且从高值指向低值的法向具有正的 x 分量。平行边界只能确定通量系数在法向上的投影，默认采用最小范数解，投影与单位系数相容时优先使用单位系数。不能根据拟合残差断言两个方向的系数均已被独立识别。

### 几何坐标证书

可选依赖为 SymPy 1.14。对 ResearchClawBench 形式的几何构造，`certify` 生成有理参数坐标并化简目标式。`check_certificate` 从坐标表达式重新验证原始题面的每条构造约束和目标。用法如下。

```python
from harness.benchmarks.geometry import certify, check_certificate

statement = "a b c = triangle a b c; h = orthocenter h a b c ? perp a h b c"
certificate = certify(statement)
assert check_certificate(statement, certificate) == 2
```

以垂心为例，构造器用三顶点坐标和减去两倍外心坐标，检查器另算两条高的点积。验证使用精确有理函数，并拒绝重合点和不支持的表达式。结论限于给定参数族中分母非零、构造有定义的情形。当前没有证明参数化覆盖所有根、内外角分支或退化情形。只统计证书数，不能把它直接当作完整定理证明数。

### ASI-Bench 离线任务依赖

公开评分契约指定 `runtime: task` 时，先在沙箱外用上游 `TaskEnvironmentManager.ensure_env` 为该题的原始依赖声明建立专用环境。用评分进程解析符号链接后的同一 Python、同一上游检出和受信任的 wheel 缓存。保留上游返回的十六位缓存键。在上游检出中建立同名空目录 `.ai4sci-bench/task-envs/<key>`，然后给 `python -m harness.benchmarks.asi_score` 增加 `--task-env /path/to/cache/<key>`。

命令会核对环境清单中的键，只把这个环境只读挂入已有位置。网络仍禁用，评分器自行检查是否命中它要求的运行环境。缓存键只用于定位，不能证明包来源。请只用自己从可信依赖构建的环境。不要使用参评程序提供的解释器或安装目录。

### 跨轮次检查 ResearchGym 的测试种子

`gym_paired` 的 `--exclude-plan` 可重复传入，每次给出此前实验的一个 `protocol.json` 文件。使用该选项时，必须提供本轮方案登记的全部排除文件。审计会校验摘要、模拟器与测试种子，拒绝缺失、重复、篡改及跨组重叠。输出中的 `verified_exclusions` 列出核对过的摘要。训练种子与开发种子在配对实验中保持相同。

若方案登记了 `control_horizon`，审计还会检查候选训练日志的实际回报步长与折扣因子。加上 `--control-logs` 后会核对历史对照方案的步长、折扣、训练日志和权重。训练更新数、采样总数与截断时各长度的样本数分别核对。

### 缺少文字或图像裁判时的开发记录

`asi_trials` 默认只选择评分完整的公开试验。若本地无法调用文字或图像裁判，创建记录时可以显式指定 `--allow-missing-judge`。只接受上游明确标记为不可用的 `llm_judge` 或 `multimodal:vlm_judge`。各试验输入、镜像、文件清单、评分分项、缺失位置及权重都必须一致，并且所有门槛检查通过。缺失其他分项、整组没有可用分项或混入完整评分均会拒绝。

框架把可用分项的原始点数与满分记为 `available_points` 和 `available_max`。按原始点数选择，平局保留传入顺序。未做百分制换算，不补零。公开总分和迁移总分保持为空。复核时会读取原始报告、重算每个候选并核对迁移程序。这种开发记录不能用于排行榜。

### 线性系统的情景优化

`harness.benchmarks.tube_mpc` 为仿真题实现椭球误差界和有限时域动作投影。需要 NumPy、SciPy、CVXPY 和 Clarabel。调用 `design(system)` 生成证书。用 `make_filter({"system": system})` 构造求解器，然后对每个状态调用 `filter_control(x, u_learning)`。

程序搜索不变性乘子，求解缩放的对数行列式优化，并对输入中的所有扰动逐个检查原尺度的矩阵不等式。构造终端集合时只接受能回到已验证集合的候选状态与控制，排除自成循环的孤立点。在线投影在各约束上保留五倍数值容差的余量。无可行解会抛出异常。求解器可能对个别乘子发出精度警告，程序会独立检查可行性，不能据此保证全局最优。证书范围只覆盖建模假设与给定情景，未验证真实设备。

### 计算方柱尾流

`harness.benchmarks.square_wake.simulate(case)` 使用 NumPy 和 Numba 在二维九速度格子上演化流场。输入包括网格、方柱位置和边长、入口速度、雷诺数、总步数、预热与采样间隔。返回实际采样下标、阻力和升力系数以及末步水平与竖直速度场。双松弛时间碰撞中的偶对称部分由给定运动黏度确定，奇对称部分用固定的 1/4 参数计算。

横向为周期边界，入口速度固定，出口使用零梯度近似。初始横向局域高斯扰动用于打破对称性，之后不驱动任何指定频率。将 `perturb=0` 可检查对称性。每一步都从固体处的动量交换计算力，采样不改变求解轨迹。程序在出现非有限数时终止。有限计算时长下力的均值可能仍在漂移，不能据此声称已达到稳态。

### 二维 XY 模型的尺寸扫描

`harness.benchmarks.xy_transition` 用周期方格上的单位复数表示自旋。更新包含棋盘格 Metropolis 步、微正则反射和 Wolff 单簇翻转。每条采样链从题面提供的状态开始，记录刚度、涡旋密度、磁化率、二阶矩关联长度和径向关联。每个温度都对所有至少保留三个尺寸的截断值拟合刚度与磁化率两条对数修正曲线。

`sample` 逐帧求二阶矩关联长度再平均。有限样本中，这个统计量与先平均结构因子再取比值会有差异。公开试验保留两种定义的结果。四条独立链各自执行完整预热和采样，代价约为单链的四倍。`estimate` 用逐块删除法估算不确定度。尺寸外推的关联长度临界比取自 [Hasenbusch 的周期方格分析，式 36](https://arxiv.org/abs/cond-mat/0502556)。温度估计受扫描间隔和系统尺寸限制。

此前方案超过两份时，可把后续排除摘要放入 `excluded_protocol_sha256` 数组。检查时该数组与已有的两个单值字段共同构成完整清单，跨字段的重复摘要也会被拒绝。

### 从复振幅恢复光学薄层参数

`optical_slab.identify` 采用适用于薄层的反余弦主值解，选择非负吸收和被动阻抗分支。按样本拟合电、磁响应的共振波长、线宽、强度与背景，再用几何参数预测这些物理量。比较纯电响应、双共振和含基底项的双共振三种机制时，逐个留出校准样品。每折的几何映射只使用该折训练样品。预测光谱通过同一个均匀薄层前向模型生成。

几何先验与正则化强度经过公开开发试验调整。留一误差用于同一配置内选择机制，不能据此宣称独立泛化成绩。若样品厚度导致多个可行相位分支，主值假设可能失效。负折射区间按采样网格首尾两点汇总，无负值时在最小值处报告零带宽。

### 几何题的特殊构造与核验

`geometry.certify` 可以处理等臂角平分线、两圆切点和成对出现的直径端点。两圆相切时先求根轴与连心线的交点，再逐一核对两边的半径。直径端点采用隐式表示，生成时比较交点的有向弦积，复核时由各对端点的中垂线重建圆心并核对半径。要求不同直径方向不平行，且没有重复端点。

对于直径、弧中点与正三角形顶点连用的构造，坐标表达式允许常量 `sqrt3`。检查器在有理数域的二次扩域中精确计算，并统一分母首项系数，再检测重合点。其余构造仍使用有理系数。证书只覆盖所选参数化和根分支。重放时需要用原始题面调用 `check_certificate`，逐项核对约束和结论。

直角三角形按第一个顶点为直角归一化。两条割线经过斜边高上的同一点时，可以把第一圆上交点的方向作为参数，再对第二个方向的共线条件分解因式。当前生成器只取其中一个因式，核验时仍需检查两个圆与两条直线的关联条件。

### 逐日土壤碳氮收支

`soil_carbon.simulate` 按代谢凋落物、结构凋落物、活性、慢性和惰性有机质的顺序保存五个库。输入为逐日摄氏温度、体积含水率、单位面积凋落物碳和氮。碳氮初始存量以千克每平方米输入，输出按克每平方米计。隐式求解器逐日核对碳输入减呼吸量和氮输入减净矿化量是否分别等于两个存量的变化。

转移路径参考 [CENTURY 模型概述](https://www.ufz.de/export/data/2/238170_Steckbrief_Century.pdf#page=3)。起始比例、环境响应和周转率属于公开样例筛选出的建模假设。矿质氮在模型外供应，未模拟植物吸收、气态损失与矿质库耗尽。日收支闭合只能验证账目，不能证明呼吸量预测准确。

### 对比三步回报的回放分布

`gym_priority.PairSampler` 保留每批前一半的均匀抽样，在后一半为每个原候选独立抽一个对手。按实际步数的折扣权重之和归一化累计奖励，选取较高者，同分保留原候选。每次插入必须与环形缓冲区同步，传入的均匀样本数组不会被修改。对手使用独立随机流，策略网络仍从完整缓冲区均匀采样。该方案增加了抽样和比较开销，不增加学习器更新数。

在训练方案中登记 `paired-return-nstep`、折扣、跨度、偶数批量大小和采样模块摘要。每个检查点与最终日志分别记录直接均匀抽取、成对选择、对手胜出以及平局次数。`gym_paired` 检查这三种成对结果的累计值不倒退，并核对双方训练步数、训练种子及未使用过的评估场景。此策略可能偏向较容易获得短期奖励的状态，其优势需要同预算对照实验验证。

### 电子转移的坐标变换与速率

`electron_transfer.modal_response` 对两组结构与笛卡尔 Hessian 使用相同的站点顺序。输入坐标以 Å 表示，质量以原子质量单位表示，二阶导数以 eV/Å² 表示。函数对两个方向分别做质量加权刚体对齐，只允许正旋转。保留的振动基适用于有六个刚体零模的非线性分子。验证时对照笛卡尔二次型与各振动模能量之和。

`mode_overlap` 报告重叠矩阵的绝对值，跨坐标系变换在取绝对值前保留正负号。方向 d 的振动坐标转入对侧基后，按对侧曲率计算能量。该任务的有效内重组能采用两方向能量的几何平均，属于公开开发样例比较后选定的约定。平均方式的适用性见[四点法再评估](https://pubs.acs.org/doi/10.1021/acsomega.7b01425)。`dielectric` 采用[两球连续介质模型](https://pure.mpg.de/rest/items/item_1480891_2/component/file_1480890/content#page=41)，`rates` 对数域结果在极小速率的线性值下溢时仍可用。该实现未处理线性分子、电子强耦合及非谐振动。

### 匿名置信区间引擎的可靠性检查

`harness.benchmarks.bootstrap_audit` 在给定重采样索引上重算百分位、反射、正态和 [BCa 区间](https://www.medcalc.org/en/manual/note-bcabootstrap.php)。它分别处理离散统计量的严格、小于等于和半权重并列计数。每个例子的覆盖目标由同一组校准样本汇总估计，因而存在估计误差。输入必须有有限端点、有效面板索引和唯一的引擎标识。

`audit` 同时计算漏覆方向、观测和校准宽度之差、辅助面板的离散程度以及移除每类诊断指标后的排名。多个引擎可以得到相同的诊断。最终排名仅在同分时按标识符排序，标识符与行位置不参与打分。这里的证据权重、容差和覆盖误差惩罚属于在公开开发题上选择的启发式规则，不能直接用作置信度或总体覆盖保证。

### 沿二维反应路径估计温度和质量效应

`harness.benchmarks.variational_rates` 使用给定的有序弧长、横向势能扫描、质量度量和温度网格。[变分过渡态方法综述](https://comp.chem.umn.edu/Truhlar/docs/1155ChemSocRev.pdf#page=7)说明了自由能极大值和最小速率的关系。本实现以反应物的纵向与横向谐振子自由能为共同零点，比较固定鞍点和自由能最大处的速率。对各同位素重新计算频率、作用量与热平均。

横向二次拟合按势能相对最低值加权，能量尺度为 2.5 kJ/mol。沿给定曲线与单调向右的网格路径分别积分，采用输入约定的半经典系数，保留作用量较小的一条。每步最多跨三个纵向网格间隔，等作用量路径优先取短路径。热平均使用 56 个低于势垒的能量点和经典越垒贡献。该离散近似只适用于正曲率的束缚反应物、内部鞍点和适合单调路径搜索的双阱。测试覆盖能量平移不变性、低温极限和固定能量下的质量缩放。

### 网格静电场与界面距离

`harness.benchmarks.continuum_field` 对规则三维网格使用七点有限体积矩阵，面系数取调和平均。边界电势固定为零。源的分配和场值的读取共用三线性权重，均匀介质的真空场用一型离散正弦变换求解。非线性分支按给定温度把电势无量纲化，对双曲正弦的输入限幅到正负 8，用阻尼牛顿迭代检查残差。高场下的限幅是数值近似。

`masks` 用网格单位的位置和物理单位的半径、间距重建体素边界。`born_radii` 在有符号距离绝对值不超过 1.5 倍间距的双侧带内查找最近点，半径以输入值为下限。两个近似参数经公开开发试验选择，换用新分辨率时应重新检查。依赖 NumPy 和 SciPy，建议在独立本地求解进程中将 BLAS 线程数设为 1。测试核对离散算子的正定性、源和读取的对偶性、均匀场抵消、非线性响应的符号对称性及界面带边界。

### 水二聚体相互作用能

`water_dimer.decompose` 对两个有序的 O、H、H 片段使用相同的二聚体基组和单体虚中心。计算单体间静电能后，将非正交占据轨道反对称化得到冻结行列式，取其与静电项之差估计交换排斥。二聚体的 Hartree–Fock 弛豫能估计诱导项，色散使用两组单体的独立粒子二阶响应。[SAPT 术语与分量](https://psicode.org/psi4manual/master/sapt.html)给出了更完整的展开。本近似没有显式计算所有交换修正，四项之和不应称作严格的 SAPT0 能量。

基组按 [Basis Set Exchange 的日历规则](https://molssi-bse.github.io/basis_set_exchange/calendarization.html)从 aug-cc-pVDZ 构建 jun-cc-pVDZ。氢原子使用 cc-pVDZ，氧原子去掉最弥散的一层 d 函数。输入位置单位为埃，输出按静电、交换、诱导和色散排列，单位为 kcal/mol。需要 PySCF 和 NumPy。

### 从周期性偏置记录重建自由能面

`periodic_bias` 在弧度坐标上处理两个周期为 2π 的角度。每次沉积记录两个角度和以 kJ/mol 计的实际高度。`surface` 从这些记录重新累加周期高斯函数，按 [well-tempered metadynamics](https://arxiv.org/abs/0803.3861) 的偏置因子换算自由能，并将全局极小值设为零。行对应第一个角度，列对应第二个角度。

`averaged` 统计每次沉积出现在多少个后半程快照中，一次加权求和得到与逐张重建后平均相同的相对能量。`basins` 使用周期邻域判断极小值，并在跨越角度边界时去重。轨迹复算只需 NumPy 和 SciPy。采样另需 OpenMM，使用 Reference 平台。`replicas` 检查所有副本的总步数和初始化种子。时间平均与多次独立采样能帮助估计波动，不能单独证明已收敛。
