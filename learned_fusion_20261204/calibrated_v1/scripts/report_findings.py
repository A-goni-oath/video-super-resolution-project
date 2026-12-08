"""Report-ready interpretation derived only from the frozen, complete evaluations."""
import os as _release_os
from env import *
import csv,torch
from metrics_core import write_csv

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def number(x):return None if x in ('N/A',None,'') else float(x)
def delta(a,b,key):
    x,y=number(a[key]),number(b[key]);return 'N/A' if x is None or y is None else x-y
def relative(a,b,key):
    x,y=number(a[key]),number(b[key]);return 'N/A' if x is None or y is None or y==0 else 100*(x/y-1)
def describe_percent(x):return f'{abs(x):.2f}% '+('lower' if x<0 else 'higher')

def build_findings(out):
    selection=json.loads((ROOT/'reports/selection.json').read_text());comparisons=[];usage=[];datasets={};paragraphs=['# Report-ready findings','','All values below come from the frozen final evaluations. Calibration and model choices used validation019 only.','']
    cn=['# 本轮结果的写作结论','','这是混合网络优化的结果材料。请把固定配准、学习融合和损失函数的影响分开写。','','## 可以直接使用的主要结论','']
    for group in ['REDS','Vimeo']:
        rows=read(out/(group+'_complete_results.csv'));by={r['method']:r for r in rows};datasets[group]=by;b=by['BasicVSRPP'];rec=by['Rec_Best'];per=by['Per_Best'];temp=by['Temporal_Best'];raw=by['TecoGAN_Raw'];registered=by['TecoGAN'];constant=by['ConstantValAlpha']
        for label,a,reference in [('Fixed registration',registered,raw),('Reconstruction objective',rec,b),('Perceptual objective',per,b),('Temporal objective',temp,b),('Learned versus constant blend',per,constant),('Temporal versus perceptual training',temp,per),('Three-frame input',by['Rec_Aligned'],by['Rec_Single']),('DoG input',by['Rec_DoG'],by['Rec_Aligned'])]:
            row={'dataset':group,'comparison':label,'method':a['method'],'reference':reference['method']}
            for key in ['psnr','ssim','lpips','fid','tlpips','temporal_residual_L1','warp_mae']:row[key+'_difference']=delta(a,reference,key)
            for key in ['lpips','fid','tlpips']:row[key+'_relative_change_percent']=relative(a,reference,key)
            comparisons.append(row)
        usage += [{k:r[k] for k in ['dataset','method','frames','alpha_mean','alpha_above_035_fraction']} for r in rows if r['alpha_mean']!='N/A']
        n=int(b['frames']);paragraphs += ['## '+group,'',f'On {group} ({n:,} evaluated GT frames), BasicVSR++ achieved {float(b["psnr"]):.4f} dB PSNR, {float(b["ssim"]):.6f} SSIM, {float(b["lpips"]):.6f} LPIPS and {float(b["fid"]):.4f} FID. The reconstruction gate changed PSNR by {delta(rec,b,"psnr"):+.4f} dB. This small numerical gain should not be described as a substantial reconstruction improvement.','',f'The perceptual gate achieved {float(per["psnr"]):.4f} dB PSNR, {float(per["ssim"]):.6f} SSIM, {float(per["lpips"]):.6f} LPIPS and {float(per["fid"]):.4f} FID. Relative to BasicVSR++, LPIPS was {describe_percent(relative(per,b,"lpips"))}, FID was {describe_percent(relative(per,b,"fid"))}, and PSNR changed by {delta(per,b,"psnr"):+.4f} dB. These results describe a reconstruction-perception trade-off rather than improvement in every metric.','',f'Fixed registration changed native TecoGAN PSNR by {delta(registered,raw,"psnr"):+.4f} dB and LPIPS by {delta(registered,raw,"lpips"):+.6f}. The native and registered baselines are both reported. This preprocessing gain must not be attributed to the learned gate.','',f'The single-frame, aligned three-frame and aligned three-frame-plus-DoG reconstruction gates achieved {float(by["Rec_Single"]["psnr"]):.4f}, {float(by["Rec_Aligned"]["psnr"]):.4f} and {float(by["Rec_DoG"]["psnr"]):.4f} dB, respectively. These experiments do not establish a large reconstruction benefit from the added input features.','']
        cn += ['### '+group,'',f'- 保真版相对 BasicVSR++ 的 PSNR 变化为 {delta(rec,b,"psnr"):+.4f} dB。差异很小，不应写成明显提升。',f'- 感知版的 LPIPS 相对变化为 {relative(per,b,"lpips"):+.2f}%，PSNR 变化为 {delta(per,b,"psnr"):+.4f} dB，FID 相对变化为 {relative(per,b,"fid"):+.2f}%。LPIPS/FID 的负值表示降低。',f'- 单独配准让原始 TecoGAN 的 PSNR 变化为 {delta(registered,raw,"psnr"):+.4f} dB。请将这个收益归因于固定网格校正。',f'- 感知版平均 alpha 为 {float(per["alpha_mean"]):.4f}，约 {100*float(per["alpha_above_035_fraction"]):.2f}% 的像素使用了大于0.35的比例，说明本实现确实没有沿用旧的35%上限。','']
        if relative(per,b,'fid')>=0:cn += ['- 本组 FID 没有改善。即使 LPIPS 降低，也不能写成全部感知质量指标都更好。','']
        if group=='REDS':
            dt=delta(temp,per,'tlpips');paragraphs += ['## Temporal loss on REDS','',f'Compared with the perceptual-only gate, temporal training changed PSNR by {delta(temp,per,"psnr"):+.4f} dB, LPIPS by {delta(temp,per,"lpips"):+.6f}, tLPIPS by {dt:+.6f}, masked GT-reference motion residual by {delta(temp,per,"temporal_residual_L1"):+.6f}, and Warp MAE by {delta(temp,per,"warp_mae"):+.6f}. '+('It did not improve test tLPIPS relative to the perceptual gate, despite being selected by validation tLPIPS. Do not claim universal temporal superiority. The motion-residual objective and feature-variation metric assess different aspects.' if dt>=0 else 'Test tLPIPS was lower for this selected temporal variant. This does not imply superiority in every quality measure.'),'']
            cn += [f'- 时序版相对感知版的 tLPIPS 变化为 {dt:+.6f}。'+('本次测试未改善该指标，不能宣称加入时序损失后闪烁指标全面更好。' if dt>=0 else '该数值降低，但仍需结合其他质量指标。'),f'- 同一比较中的 GT 参考运动残差变化为 {delta(temp,per,"temporal_residual_L1"):+.6f}，Warp MAE 变化为 {delta(temp,per,"warp_mae"):+.6f}。指标不必同向变化。','']
        else:paragraphs += ['Vimeo provides center-frame GT only. GT-referenced temporal measures are unavailable and remain N/A.','']
    runs=[];aliases={}
    for alias,item in selection['test_models'].items():aliases.setdefault(str(Path(item['path']).parent),[]).append(alias)
    for folder in sorted((ROOT/'checkpoints').iterdir()):
        if not (folder/'complete.json').exists():continue
        cfg=json.loads((folder/'config.json').read_text());done=json.loads((folder/'complete.json').read_text());state=torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
        runs.append({'run':folder.name,'mode':cfg['mode'],'width':cfg['width'],'parameters':cfg['parameters'],'steps':cfg['steps'],'lambda_LPIPS':cfg['per'],'lambda_temporal':cfg['temp'],'oracle_aux_steps':cfg['oracle_warmup'],'selected_checkpoint_step':state['step'],'seconds':done['seconds'],'test_aliases':';'.join(aliases.get(str(folder),[])),'seed':cfg['seed']})
    write_csv(out/'all_training_runs.csv',runs);write_csv(out/'key_comparisons.csv',comparisons);write_csv(out/'alpha_usage.csv',usage)
    unique_steps=sum(r['steps'] for r in runs);parameters=json.loads((Path(selection['test_models']['Rec_Best']['path']).parent/'config.json').read_text())['parameters']
    paragraphs += ['## Training effort','',f'The experiment completed {len(runs)} unique training runs and {unique_steps:,} optimizer updates. The selected gate contains {parameters:,} trainable parameters. BasicVSR++, TecoGAN, SPyNet and LPIPS weights remain frozen. Full settings are in all_training_runs.csv. The same-budget input ablation must be distinguished from the wider oracle-warmup refinement.','', '## Evidence limits','','Paired bootstrap intervals describe test sampling at clip/source-video level, not uncertainty across independent training seeds. Ratios are blending coefficients, not calibrated uncertainty probabilities. The network does not explicitly recognize faces or text. Wild results use the archived self-filmed clip and separately labeled stock footage, with synthetic downsampling and no native GT quality scores.','']
    cn += ['## 文件对应关系','','- key_comparisons.csv：各组件的绝对差值和相对变化，已由真实总表计算。','- alpha_usage.csv：比例图的平均权重及超过旧35%上限的像素比例。','- all_training_runs.csv：全部独立训练运行，避免把 Rec_Best 等别名重复计入训练次数。','- paired_bootstrap95.csv：抽样置信区间；跨0不能说差异显著。','- figures：各方法的独立PNG、统一裁剪、配准对照、输入及混合控制消融图。','', '## 表述边界','','不要把 oracle 当成推理结果，不要把固定配准的收益当成融合学习的收益。单帧/三帧/DoG的微小数值差异不足以证明大幅提升。比例图也不等同于人脸或文字识别结果。','']
    (out/'Report_ready_paragraphs.md').write_text('\n'.join(paragraphs),encoding='utf-8');(out/'实际结果与写作结论.md').write_text('\n'.join(cn),encoding='utf-8-sig')
    definitions=[
      {'metric':'PSNR','direction':'higher','meaning':'Pixel reconstruction fidelity computed from RGB MSE','protocol':'RGB uint8, crop_border0; per-frame dB then mean','GT_required':'yes'},
      {'metric':'SSIM','direction':'higher','meaning':'Local luminance, contrast and structural agreement','protocol':'BasicSR-equivalent RGB, 11x11 Gaussian sigma1.5 valid windows; crop_border0','GT_required':'yes'},
      {'metric':'LPIPS','direction':'lower','meaning':'Paired spatial perceptual-feature distance to GT','protocol':'Frozen AlexNet, LPIPS v0.1, RGB normalized to[-1,1]','GT_required':'yes'},
      {'metric':'FID','direction':'lower','meaning':'Difference between complete generated and GT image-feature distributions','protocol':'torch-fidelity Inception-v3-compat2048; computed per dataset, not per-frame averages','GT_required':'GT/reference distribution'},
      {'metric':'tLPIPS','direction':'lower','meaning':'Absolute difference between GT and SR consecutive-frame LPIPS changes','protocol':'abs(LPIPS(GTprev,GTcur)-LPIPS(SRprev,SRcur)); raw scale without x100; within clips only','GT_required':'consecutive GT'},
      {'metric':'temporal_residual_L1','direction':'lower','meaning':'Difference between GT and SR input-flow-compensated RGB residuals','protocol':'Frozen LR SPyNet flow, HR displacement x4, common validity masks, normalized RGB[0,1]','GT_required':'consecutive GT'},
      {'metric':'Warp MAE','direction':'lower with caution','meaning':'SR change after input-flow compensation; blur can also lower this value','protocol':'Same input SPyNet flow and valid masks, normalized RGB[0,1]','GT_required':'no'}]
    write_csv(out/'metric_definitions.csv',definitions)
    write_json(ROOT/'reports/training_effort.json',{'unique_completed_runs':len(runs),'total_optimizer_updates':unique_steps,'selected_gate_parameters':parameters,'selected_aliases_not_counted_as_additional_training_runs':True})
