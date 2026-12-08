# 报告材料入口

本包对应本轮学习混合网络优化，包含统计数据、写作说明和图片。

建议依次阅读：

1. [实际结果与写作结论](实际结果与写作结论.md)：主要收益及没有改善的部分。
2. [总表](Results.xlsx)：REDS、Vimeo、Wild、Validation四个工作表。
3. [可直接用于报告的英文段落](Report_ready_paragraphs.md)及[方法与评测说明](Report_notes.md)。
4. [报告使用说明](报告使用说明.md)：数据划分、消融及表述边界。

## 图片

figures下按数据组、片段和帧号分文件夹，保存每种方法的独立PNG、统一裁剪、输入消融、固定混合对照和配准对照。REDS与Vimeo各2个示例，自拍视频与网络素材各1个。

alpha=0表示完全使用BasicVSR++，alpha=1表示完全使用配准后的TecoGAN。热力图红色表示TecoGAN权重较高，不是伪影风险较高；不能套用旧Risk Map的颜色含义。有效光流掩膜表示对齐可用性，不是人脸或文字检测掩膜。

## 数据使用

REDS使用3000帧，Vimeo使用7824个中心GT帧。不要直接与旧400帧子集表混合平均。Wild的GT指标为N/A。raw_metrics提供逐帧、逐片段及帧对记录。

Rec_Best是选定保真模型的别名，本次与Rec_OracleWarm32对应；不能重复计为一次额外训练。全部独立训练记录见all_training_runs.csv。

fusion_latency.csv中的gate-only数值只统计融合网络。特征准备列还可能包含缓存文件读取，不能当作整条流水线FPS或用来排名三种模型速度。

source_plan.txt保留用户提供的原始混合网络方案。registration.json和evaluation_protocol.json记录实际附加的固定配准及统一评测协议。
