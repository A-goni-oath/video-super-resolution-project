"""Frozen checkpoints, recipes and training provenance for both sample tables."""
import os as _release_os
from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from hpc_sample_variants import MAIN,recipes
M=P/'metrics/hpc_samples'
def main():
    files={
      'EDSR':'third_party/BasicSR/experiments/pretrained_models/EDSR/EDSR_Mx4_f64b16_DIV2K_official-0c287733.pth',
      'EDSR-L':'third_party/BasicSR/experiments/pretrained_models/EDSR/EDSR_Lx4_f256b32_DIV2K_official-76ee1c8f.pth',
      'EDSR-Finetuned-10k':'third_party/BasicSR/experiments/course_EDSR_Mx4_REDS_finetune_30k/models/net_g_10000.pth',
      'EDVR':'third_party/BasicSR/experiments/pretrained_models/EDVR/EDVR_L_x4_SR_REDS_official-9f5f5039.pth',
      'BasicVSRPP':'downloads/basicvsrpp/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth',
    }
    weights={n:{'path':f,'sha256':hashlib.sha256((P/f).read_bytes()).hexdigest(),'key':'params_ema' if n=='EDSR-Finetuned-10k' else 'generator.* in state_dict' if n=='BasicVSRPP' else 'params'} for n,f in files.items()}
    weights['TecoGAN']={'files':{str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((P/'third_party/TecoGAN/model').glob('TecoGAN.*'))},'runtime':'Original TF1 graph, num_resblock16, warmup [5,4,3,2,1], independent state reset each clip, CPU intra4/inter1. All new clips use this runtime; floating arithmetic may differ by one uint8 level from historical default-thread runs.'}
    rows=[]
    for method,recipe in recipes().items():
        rows.append({'method':method,'role':'main' if method in MAIN else 'ablation','recipe':recipe,'datasets':['REDS-sample','Vimeo-LR'],'training':'REDS train_sample000-018, 30k completed, validation019 selected 10k EMA' if method=='EDSR-Finetuned-10k' else 'No additional training; official pretrained branches or deterministic operations'})
    data={'checkpoint_files':weights,'experiments':rows,'main_methods':len(MAIN),'total_experiments':len(rows),'selection':'Frozen existing settings, no per-test-dataset checkpoint or parameter selection','legacy_subset_results':'Retained separately; not represented as full HPC sample results'}
    (M/'experiment_registry.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(len(rows),'experiments,',len(MAIN),'main methods, both datasets',flush=True)
if __name__=='__main__':main()
