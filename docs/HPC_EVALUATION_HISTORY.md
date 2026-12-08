# 课程 HPC 两组 Sample Data：完整评测补齐

日期：2026-11-23。用户已确认本地 `project1_video_sr` 即从课程 HPC 下载的数据。本次不下载第三方替代集，不将原12段Vimeo抽样扩写为全量结果。

> **2026-11-25完成核验：两组完整HPC样本的19种正式方法均已完成并自动停止。** REDS每方法30段/3000帧/2970时序对，Vimeo每方法7824段/7824张中心GT，两组各19个FID均已保存。两张主表共38行全部为`complete`，独立检查记录见`metrics/hpc_samples/main_19_completion_verified.json`。用户暂缓的30组消融没有启动；不能称49组全部完成。本文后面的“准备时未完成”为历史实施记录，以本条及实际表格为当前状态。

- [REDS-sample正式19方法最终表](metrics/hpc_samples/REDS_sample_results.csv)
- [Vimeo-LR正式19方法最终表](metrics/hpc_samples/Vimeo_LR_results.csv)
- [最新写作交接包](写作交接包_20261125.zip)

> 2026-11-25任务范围调整：用户要求先完成两组数据的19种正式方法，暂缓后续30组消融。`metrics/hpc_samples/run_selection.json` 已设置 `run_ablations=false`；完成时总状态为 `main_19_complete`，不代表49组全部完成。30组表项保留pending，不自动运行。

进度日志某些行的`methods=49`是注册配置总数；本次进程参数为`--phase main`，只执行其中19种正式方法。以实际数据库覆盖及运行阶段判断，不把配置数量当作已执行数量。

> 2026-11-25运行修复：上次在Vimeo第6072段提交成绩后，Windows拒绝替换进度JSON导致任务停止。现对进度/CSV替换加入文件占用重试，监控写入失败不再终止计算。已用真实Windows共享锁验证；仅调整文件I/O，AST检查确认模型、路由、指标和数值表达式保持不变。已保存成绩全部保留，仅迁移评测脚本的I/O修复指纹；证据为`metrics/hpc_samples/io_repair_20261125.json`。全量仍未完成，以运行状态及表格完整样本数为准。

## 数据范围与身份

| 数据组 | 片段 | LR帧 | 可评GT帧 | LR→HR | GT参考时序帧对 |
|---|---:|---:|---:|---|---:|
| REDS-sample | 30，000–029 | 3000 | 3000 | 320×180→1280×720 | 2970 |
| Vimeo-LR | 7824 | 54768 | 7824，只有im4 | 112×64→448×256 | 不具备连续GT |

路径：REDS 使用 `val_sharp_bicubic` 与 `val_sharp`；Vimeo 使用 `vimeo90k_test/low_resolution` 与 `target`。Vimeo 的 `input` 是已双三次放大后的图像，**不是4×超分模型的原始LR输入**。

`metrics/hpc_samples/dataset_manifest.json` 列出所有片段、输入/GT路径及 SHA-256；相应 `.sha256` 保护清单本身。来源为用户声明，未连接远端HPC再次比较。

训练1900帧（train_sample000–018）、验证100帧（019）与两组测试GT之间未发现字节完全相同的文件；这不是感知近重复检查，也不保证官方模型的预训练数据从未包含这些场景。

## 哪些实验列两组结果

冻结 `experiment_registry.json`，**19个正式方法＋30组既有消融＝49种配置**，每组配置均测试两套数据：

- 正式方法：Bicubic、Lanczos、时间平均及Unsharp、EDSR-M、EDSR-L、EDSR-FT10k、EDVR、TecoGAN、BasicVSR++、EDVR各代融合与BasicVSR++融合，详见注册表。
- 消融：其他时间权重、Unsharp参数、固定混合、风险权重/alpha上限、简单/光流时间平滑、V3纹理门控、LR回投强度。
- 当前批次不增加新的训练。EDSR微调仍使用已选定10k EMA检查点（训练共完成30k，在训练划分019上选出10k），同一检查点测试两组。
- 本地Vimeo目录readme明确为测试集，不用于微调。若未来做Vimeo微调，必须另有训练/验证划分和检查点选择依据。

旧REDS400帧表、Vimeo12段表保留为带明确范围的历史结果。新全量成绩写到独立目录，不覆盖旧结果。

## 评测协议

- 两组分开汇总，不计算混合总平均；每组所有方法使用同一份GT、同一测试范围及顺序。
- RGB、crop_border=0、4×、LPIPS AlexNet v0.1 [-1,1]。
- PSNR/SSIM/LPIPS逐对应GT帧平均。
- PSNR/SSIM使用float64 CUDA加速，保持BasicSR相同公式、11×11/sigma1.5 Gaussian有效窗口；通过与CPU参考的数值一致性检查，容差1e-10。没有降分辨率、裁掉额外区域或改用近似感知指标。
- FID为torch-fidelity Inception-v3-compat、2048维特征，分别使用3000/7824张有GT的输出；只在对应方法覆盖完整范围后计算，相关视频样本仍有统计局限。
- REDS tLPIPS使用原项目公式：GT相邻帧LPIPS与SR相邻帧LPIPS的绝对差，不跨视频；GT-TWE/Warp MAE继续作为辅助量。
- Vimeo只有中心GT，PSNR/SSIM/LPIPS/FID可评；当前GT参考tLPIPS、GT-TWE及成套GT光流辅助评测标记N/A，并写明原因。没有杜撰其余六帧GT。
- 时序模型使用同一段完整7帧上下文，输出中心im4；EDVR中心窗口im2–im6。跟踪/时间平滑先从im1开始更新历史，再评中心帧，片段之间重置。
- 旧V3/V4原代码掩膜固定720p；新批处理保持640×360检测/跟踪坐标，再正确映射到各自HR分辨率，避免把720p掩膜直接用于448×256。
- TecoGAN保持原始TF1图、官方检查点及5帧反射warm-up，用常驻session减少7824次初始化开销；每段重置循环状态。固定CPU线程数后，与历史CLI输出可有最多1个uint8量化级的浮点差异，不声称位级一致。
- 速度另行比较；本流水线含质量、特征提取及缓存开销，其运行耗时不能冒充模型FPS。

## 实施顺序及运行状态

1. 完成所有数据清单与字节哈希，检查训练/测试精确文件重叠。
2. 在两组各一个片段上冒烟测试49种配置；REDS冒烟只取前5张GT，不能当作完整测试。
3. 后台生成REDS全部模型缓存，并完成REDS正式19方法。
4. 后台生成Vimeo全部模型缓存，完成Vimeo正式19方法。
5. 完成两组剩余30种消融并分别汇总。

**本说明准备时，全量流程尚未完成。** 是否完成必须读取输出CSV的 `status`、`clips_completed`、`evaluated_frames`，或查看下面的状态命令，不能由已有脚本/空表推断已完成。正式全量行应分别为30段/3000帧与7824段/7824张中心帧；REDS时序2970对。`partial`、`pending`均不能用于最终报告。

49种配置首个Vimeo片段评测约4.6秒，且未包含前期模型推理。完整Vimeo为小时级工作，具体耗时取决于方法、硬盘和前后台负载，不承诺几分钟完成。

## 运行与恢复

从项目根目录执行：

```powershell
# 启动；若同一任务已经运行，不重复启动
.\Start-HpcSampleEvaluation.ps1

# 查看后台PID、当前阶段和每方法覆盖数量
.\Start-HpcSampleEvaluation.ps1 -Status
```

进程以隐藏窗口运行，输出写日志，不依赖VS Code终端持续打开。电脑需保持开机且不休眠；若关机或进程失败，重新运行启动脚本，从已有完整缓存及SQLite已提交片段继续。

缓存和评测分片原子写入；错误写入 `suite_stderr.log` 和 `suite_state.json`。缓存绑定数据清单和检查点注册表；评测数据库另绑定脚本/协议哈希，拒绝悄悄混用改过的方法。不要在运行中改数据、检查点或评测脚本。

## 文件入口

目录均相对 `metrics/hpc_samples/`：

| 文件 | 内容 |
|---|---|
| `REDS_sample_results.csv` | 正式19方法，REDS单独列示 |
| `Vimeo_LR_results.csv` | 正式19方法，Vimeo单独列示 |
| `REDS_sample_all_experiments.csv` | REDS全部49配置 |
| `Vimeo_LR_all_experiments.csv` | Vimeo全部49配置 |
| `dataset_manifest.json` | 所有原始数据与哈希、划分审计 |
| `experiment_registry.json` | 检查点路径/哈希、参数与训练说明 |
| `evaluation_protocol.json` | 实际评测定义和版本 |
| `scores.sqlite` | 逐片段/逐方法质量、逐帧对指标及FID特征，支持断点续跑 |
| `suite_state.json` | 总任务状态；`complete`才表示全部阶段完成 |
| `gpu_progress.json`、`tecogan_progress.json`、`evaluation_progress.json` | 各阶段进度 |
| `suite_stdout.log`、`suite_stderr.log`、`tecogan_worker.log` | 持久日志 |
| `smoke_both/`、`smoke_final/` | CPU参考与CUDA等价实现的小规模冒烟结果，禁止当最终数据 |

缓存为无损NPZ（`results/hpc_samples/cache`），只保存模型分支；融合/插值/消融逐片段生成并评测，不额外保存几十份完整PNG。这减少磁盘占用，不降低评测分辨率。已有代表性处理视频保持原位；全量数值评测不意味着所有7824段的所有消融视频也已导出。

报告中每项实验应写清楚：训练数据、验证数据、检查点、测试组及样本量。REDS微调→Vimeo测试可以标注为跨数据集迁移结果；不能写成“Vimeo微调模型”。
