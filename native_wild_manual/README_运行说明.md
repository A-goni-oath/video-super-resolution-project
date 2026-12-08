# 下载视频原生像素裁剪实验

脚本创建时没有启动模型。每一步须手动运行，前一步成功才继续。

输入：input/00000000.png 至 00000059.png，共60帧480×272。
prepare会解码下载的2560×1440原片，逐像素确认这些输入确实是原片第30–89帧的固定裁剪(x=800,y=840,w=480,h=272)，没有空间降采样或时间重采样；如不匹配则停止。不是整个原视频的全画面超分。

在PowerShell中执行：

```powershell
cd J:\3201_project\project1_vsr\native_wild_manual
.\Run-Stage.ps1 prepare
.\Run-Stage.ps1 check
.\Run-Stage.ps1 bpp-smoke
.\Run-Stage.ps1 bpp
.\Run-Stage.ps1 teco
.\Run-Stage.ps1 fusion
.\Run-Stage.ps1 videos
```

请逐条执行。脚本自动通过conda run使用J:\3201_project\.envs中的正确环境：teco用tecogan37，其余用torch310。无需手动切换环境。每步日志位于logs。

check只做环境导入及小尺寸CUDA可变形卷积检查；不对视频推理。BasicSR导入如报依赖缺失，应修复后重新检查，不跳过。

2026-12-08：完整推理曾发生c10.dll访问冲突，原因尚未确定。新增bpp-smoke先检查原尺寸6帧CPU缓存路径，不保存方法输出。故障追踪启用faulthandler和同步CUDA报错；BPP使用no_grad替代inference_mode、单CPU线程、光流分批1，降低峰值及保留更完整的tensor bookkeeping。它们不改变权重、分辨率或全60帧上下文，但新环境数值等价尚未实测验证。先关闭占用内存/显存的程序，短测试失败则停止，发送新日志。完整阶段必须先有冒烟通过记录。

第二次60帧追踪在forward_2的CPU缓存转移处发生访问冲突，6帧原路径已通过。不能据此断言根因是内存不足。为降低长序列宿主内存分配压力，改为FP32文件映射保存四路传播特征，保留全部60帧与原算子。新增scripts/disk_features.py只适配缓存列表的append/get/set/pop/反转语义。bpp-smoke须重新运行，实际比较6帧旧CPU缓存与新文件缓存输出，最大绝对误差≤1e-6才准许运行完整阶段。完整缓存约8GB（含短测试合计约8.8GB），均位于本实验cache内，不覆盖旧实验。该方案尚未实际运行，不能提前宣称故障已解决。

bpp使用原有官方BasicVSR++权重及274张量严格加载，保留完整60帧双向上下文；只将CPU特征缓存触发阈值降为20以控制显存，不把视频切成20帧块。CPU内存仍有较大需求。关闭占用显存较多的应用；不要并行执行各阶段。

teco使用原TF1冻结生成器及光流网络，CPU运行。镜像预热索引5,4,3,2,1，与原实验一致。其输出为TecoGAN_Raw；融合阶段才应用原验证集固定(-1.5,-1.5)HR像素配准。禁止再次配准。

fusion从原models_frozen.json读取Rec_Best、Per_Best、Temporal_Best，核对SHA256和配准元数据。固定原训练参数，不进行微调，不使用任何GT。时序版是加入时序损失训练的既有网络，不是临时添加的新平滑算法。

输出：results下7个方法目录，各60张1920×1088PNG；videos下单方法视频、native_input.mp4、comparison_native.mp4；figures下native_comparison_frame30.png和crop_location.png。报告图预先固定使用局部第30帧，即原片第60帧。

网络片段不是自拍视频；原生像素指保留下载视频解码后的像素，不代表传感器RAW或已证明原始拍摄退化。不存在原生4倍高清GT，不计算PSNR/SSIM/LPIPS/FID/GT参考tLPIPS。

本脚本暂不计算新的Warp MAE。之前合成下采样实验的0.009276等数值不属于本次实验，不能移用。旧实验和旧指标全部保留。

仅完成基础语法检查，不代表当前新装环境已经通过实际导入或推理检查。若失败，保留该阶段日志，停止后续步骤。
