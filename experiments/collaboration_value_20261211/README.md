# 复现 CV1 开发实验

从本目录执行。需要官方 HotpotQA v1.1 训练集 JSON、MAB2 既有曝光清单和两个本地 Qwen2.5 Instruct 检查点。模型目录下分别使用 Qwen2.5-0.5B-Instruct 与 Qwen2.5-3B-Instruct 两个名称。私有曝光清单用于重建这次题单；直接取得原始盲题单与单独的评分键也可跳过准备步骤。公共仓库仅提供代码、冻结规约和汇总。

```powershell
python panel.py --source $TrainJson --exposures $ExposureUnion --out $Private
python run_panel.py --private $Private --models $ModelRoot --strong-precision nf4 --preflight-seconds 0
python summarize.py --private $Private --out RESULTS.json
python retrieval_audit.py --source $TrainJson --panel (Join-Path $Private 'panel.jsonl') --out RETRIEVAL_COVERAGE.json
python stale_audit.py --private $Private --out STALE_CREDIT_AUDIT.json
python test_costs.py -v
```

复现者将实际发生的预检秒数传入 run_panel.py，未做预检时填 0。正式实验的同一张卡串行执行六个条件，每项保留固定顺序、批量 4、同一随机种子和一个分片。独立投票的随机序列依赖当前批的题目，变更批量或分片会改变采样。实际环境为 Windows、PyTorch 2.4.1+cu121、Transformers 4.51.3、Accelerate 1.6.0 及 bitsandbytes 0.48.2。模型通过本地权重加载，推理阶段可离线运行。

panel.jsonl 仅含 id、question、context。key.jsonl 仅供评分。每个系统的私有逐题预测包含实际调用记录，单边系统另引用已观测的那一条原始笔记。服务成本按该系统从头服务所需的输入和输出 token、逻辑调用以及实测批耗时分摊计算。新增执行费用仅统计本次确实重新执行的调用。execution.json 记录从启动每个进程到退出的墙钟，包括加载、重试和日志；检索准备、评分和发布在 CPU 上完成。各系统共享一次离线检索，未单独计量在线检索或用户交互延迟。模型价格与能源消耗均未估算。

答案指标遵循 HotpotQA 官方答案评测，包括 yes/no/noanswer 对不匹配答案的处理。[官方评分实现](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)

## 同题检索范围干预

将原四篇作为不可修改的前缀，并按原排序补齐同题剩余六个候选篇。给两个私有目录分别指定不同的路径。用 CV1 报告的实际进程时间扣减总上限，两轮合计不超过 3 GPU 小时。

```powershell
python context_extension.py prepare --source $TrainJson --baseline $Private --target $Expanded
$first = Get-Content -Raw (Join-Path $Private 'execution.json') | ConvertFrom-Json
$remaining = [math]::Floor(10800 - $first.preflight_seconds - ($first.attempts | Measure-Object seconds -Sum).Sum)
python run_panel.py --private $Expanded --models $ModelRoot --strong-precision nf4 --preflight-seconds 0 --budget-seconds $remaining
python context_extension.py compare --baseline $Private --target $Expanded --coverage-source $TrainJson --out CONTEXT_RESULTS.json
python stale_audit.py --private $Expanded --out STALE_CREDIT_EXPANDED.json
python retrieval_audit.py --source $TrainJson --panel (Join-Path $Expanded 'panel.jsonl') --documents 10 --out RETRIEVAL_COVERAGE_EXPANDED.json
```
