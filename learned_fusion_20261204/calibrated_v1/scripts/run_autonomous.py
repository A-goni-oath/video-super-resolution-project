"""Bounded validation-only optimization, supervised workers, and final report generation."""
import os as _release_os
from env import *
import ctypes,subprocess,threading,time,hashlib,csv,traceback,msvcrt,copy
PY=Path(_release_os.environ.get('VSR_TORCH_PYTHON',sys.executable));TF=Path(_release_os.environ['VSR_TECOGAN_PYTHON'])
STOP=threading.Event();HANDLES=[]
def alive(pid):
    if not pid:return False
    kernel=ctypes.windll.kernel32;kernel.OpenProcess.restype=ctypes.c_void_p;handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False
    value=ctypes.c_ulong();kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(value));kernel.CloseHandle(ctypes.c_void_p(handle));return value.value==259
def launch(role,python,args):
    log=(ROOT/'logs'/(role+'.log')).open('a',encoding='utf-8');HANDLES.append(log)
    child=subprocess.Popen([str(python),'-u',str(ROOT/'scripts'/args[0]),*args[1:]],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Started',role,child.pid,flush=True);return child
def roles():
    clips=load_manifest()['clips'];training=[c for c in clips if c['group'] in ['validation','train']];tests=[c for c in clips if c['group'] not in ['validation','train']]
    result={
      'bpp_train':{'python':PY,'args':[str(BASE_ROOT/'scripts/bpp_cache.py'),'--groups','validation','train'],'clips':training,'branch':'B'},
      'bpp_test':{'python':PY,'args':[str(BASE_ROOT/'scripts/bpp_cache.py'),'--groups','REDS','Vimeo','Wild-self','Wild-stock'],'clips':tests,'branch':'B'},
      'teco_train':{'python':TF,'args':[str(BASE_ROOT/'scripts/teco_cache.py'),'--groups','validation','train','--shards','3','--shard','0'],'clips':training[0::3],'branch':'G'},
      'patches':{'python':PY,'args':['make_patches.py'],'clips':[],'branch':'patches'},
    }
    for shard in (1,2):result['teco_train_'+str(shard)]={'python':TF,'args':[str(BASE_ROOT/'scripts/teco_cache.py'),'--groups','validation','train','--shards','3','--shard',str(shard)],'clips':training[shard::3],'branch':'G'}
    for shard in range(4):result['teco_test_'+str(shard)]={'python':TF,'args':[str(BASE_ROOT/'scripts/teco_cache.py'),'--groups','REDS','Vimeo','Wild-self','Wild-stock','--shards','4','--shard',str(shard),'--threads','2'],'clips':tests[shard::4],'branch':'G'}
    adopted=json.loads((ROOT/'adopted_workers.json').read_text()) if (ROOT/'adopted_workers.json').exists() else {}
    # PIDs can be reused after a shutdown. Adopt only matching experiment commands.
    command="Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    raw=subprocess.check_output([r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe','-NoProfile','-Command',command],text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    current=json.loads(raw) if raw.strip() else [];current=current if isinstance(current,list) else [current];commands={p['ProcessId']:(p.get('CommandLine') or '').lower() for p in current}
    for name,r in result.items():
        pid=adopted.get(name);expected=str(ROOT/'scripts'/r['args'][0]).lower();r['pid']=pid if expected in commands.get(pid,'') else None;r['restarts']=0
    return result
def role_complete(r):
    if r['branch']=='patches':return all((ROOT/'cache/patches'/g/'complete.json').exists() for g in ['train','validation'])
    return all(branch_file(c,r['branch']).exists() and (r['branch']!='B' or flow_file(c).exists()) for c in r['clips'])
def supervise(workers):
    while not STOP.is_set():
        status={}
        for name,r in workers.items():
            complete=role_complete(r);is_alive=alive(r['pid'])
            waiting_for_training=name.startswith('teco_test_') and any(not role_complete(workers[n]) for n in ['bpp_train','teco_train','teco_train_1','teco_train_2'])
            if not complete and not is_alive and not waiting_for_training and r['restarts']<4:
                child=launch(name,r['python'],r['args']);r['pid']=child.pid;r['restarts']+=1;is_alive=True
            status[name]={'pid':r['pid'],'alive':is_alive,'complete':complete,'restarts':r['restarts'],'waiting_for_training_priority':waiting_for_training}
        write_json(ROOT/'workers_status.json',status)
        write_json(ROOT/'adopted_workers.json',{name:r['pid'] for name,r in workers.items()})
        STOP.wait(10)
def state(stage,**kw):write_json(ROOT/'pipeline_state.json',{'stage':stage,'pid':os.getpid(),'updated_unix':time.time(),**kw});print(stage,json.dumps(kw),flush=True)
def run(role,args):
    state(role)
    for attempt in range(3):
        child=launch(role,PY,args);code=child.wait()
        if code==0:return
        print('Stage failed, resume attempt',role,attempt+1,code,flush=True);time.sleep(15)
    raise RuntimeError(role+' failed three times; inspect logs/'+role+'.log')
def train(name,mode='aligned_dog',steps=8000,init=None,per=0,temp=0,warm=0,width=24,lr=.0003):
    folder=ROOT/'checkpoints'/name
    if (folder/'complete.json').exists():return folder/'best.pth'
    args=['train_fusion.py','--name',name,'--mode',mode,'--steps',str(steps),'--width',str(width),'--lr',str(lr)]
    if init:args+=['--init',str(init)]
    if per:args+=['--per',str(per)]
    if temp:args+=['--temp',str(temp)]
    if warm:args+=['--oracle-warmup',str(warm)]
    run(name,args);return folder/'best.pth'
def validate_models(tag,models):
    registry={n:{'path':str(p)} for n,p in models.items()};path=ROOT/(tag+'_models.json');write_json(path,registry)
    if not (ROOT/'reports'/tag/'complete.json').exists():run(tag,['evaluate.py','--groups','validation','--models',str(path),'--output',tag])
    rows=json.loads((ROOT/'reports'/tag/'summary.json').read_text());return {r['method']:r for r in rows}
def mode_of(path):
    import torch
    data=torch.load(path,map_location='cpu',weights_only=False);return data['mode'],data['width']
def main():
    lock=(ROOT/'runtime/autonomous.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:print('Already running',flush=True);return
    state('preparing_frozen_training_and_test_branches')
    workers=roles();thread=threading.Thread(target=supervise,args=(workers,),daemon=True);thread.start()
    try:
        run('core_tests',['tests_core.py'])
        training_clips=[c for c in load_manifest()['clips'] if c['group'] in ['train','validation']]
        while not role_complete(workers['patches']):
            state('waiting_for_patch_cache',training_clips_ready=sum(branch_file(c,'G').exists() for c in training_clips),training_clips_expected=len(training_clips))
            if any(r['restarts']>=4 and not alive(r['pid']) and not role_complete(r) for r in workers.values()):raise RuntimeError('Data worker repeatedly failed; see worker logs')
            time.sleep(30)
        run('oracle_validation',['oracle_check.py'])
        rec={}
        for name,mode in [('Rec_Single','single'),('Rec_Aligned','aligned'),('Rec_DoG','aligned_dog')]:rec[name]=train(name,mode)
        vr=validate_models('validation_rec',rec);winner=max(rec,key=lambda n:vr[n]['psnr']);best_rec=rec[winner]
        write_json(ROOT/'reports/rec_selection.json',{'criteria':'maximum full-frame validation019 PSNR; no test scores','winner':winner,'rows':vr})
        # If a small gate underfits the available complementarity, try a separately labeled
        # wider train-GT oracle warmup, followed by pure reconstruction optimization.
        if vr[winner]['psnr']-vr['BasicVSRPP']['psnr']<.15:
            extra=train('Rec_OracleWarm32','aligned_dog',steps=8000,warm=1000,width=32)
            more=validate_models('validation_rec_refine',{**rec,'Rec_OracleWarm32':extra})
            rec['Rec_OracleWarm32']=extra;vr=more;winner=max(rec,key=lambda n:vr[n]['psnr']);best_rec=rec[winner]
        mode,width=mode_of(best_rec)
        perceptual={}
        for weight in (.0005,.002,.008):
            name='Per_'+str(weight).replace('.','p');perceptual[name]=train(name,mode,steps=3000,init=best_rec,per=weight,width=width,lr=.0001)
        vp=validate_models('validation_per',{**{'Rec_Best':best_rec},**perceptual})
        feasible=[n for n in perceptual if vp[n]['psnr']>=vp['Rec_Best']['psnr']-.5]
        per_feasible=bool(feasible)
        if not feasible:feasible=list(perceptual)
        pername=min(feasible,key=lambda n:vp[n]['lpips']);best_per=perceptual[pername];per_weight=json.loads((best_per.parent/'config.json').read_text())['per']
        temporal={}
        for weight in (.005,.02,.08):
            name='Temporal_'+str(weight).replace('.','p');temporal[name]=train(name,mode,steps=3000,init=best_per,per=per_weight,temp=weight,width=width,lr=.0001)
        vt=validate_models('validation_temporal',{'Rec_Best':best_rec,'Per_Best':best_per,**temporal})
        feasible=[n for n in temporal if vt[n]['psnr']>=vt['Per_Best']['psnr']-.3 and vt[n]['lpips']<=vt['Per_Best']['lpips']*1.05]
        temp_feasible=bool(feasible)
        if not feasible:feasible=list(temporal)
        tempname=min(feasible,key=lambda n:vt[n]['tlpips']);best_temp=temporal[tempname]
        models={**rec,'Rec_Best':best_rec,'Per_Best':best_per,'Temporal_Best':best_temp}
        registry={n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in models.items()}
        selection={'selection_data':'train_sample019 only; original project test scenes were previously explored but no test scores are used for this model selection','reconstruction_winner':winner,'perceptual_winner':pername,'temporal_winner':tempname,'perceptual_feasibility':{'max_PSNR_drop':.5},'temporal_feasibility':{'max_PSNR_drop':.3,'max_LPIPS_relative_increase':.05},'test_models':registry,'validation_reconstruction':vr,'validation_perceptual':vp,'validation_temporal':vt,'constant_alpha':json.loads((ROOT/'constant_alpha.json').read_text())}
        selection['perceptual_constraints_met']=per_feasible;selection['temporal_constraints_met']=temp_feasible
        selection['temporal_weight_selection_metric']='full-frame validation019 tLPIPS, subject to PSNR and LPIPS guardrails; per-run checkpoints use patch masked residual'
        write_json(ROOT/'models_frozen.json',registry);write_json(ROOT/'reports/selection.json',selection)
        run('preliminary_report',['make_report.py','--validation-only'])
        # Test once, with the registry frozen; the evaluator can stream while cache workers finish.
        run('complete_HPC_test',['evaluate.py','--groups','REDS','Vimeo','--models',str(ROOT/'models_frozen.json'),'--output','final_HPC'])
        run('qualitative_figures',['make_figures.py'])
        run('final_report',['make_report.py'])
        state('complete',all_required_work_complete=True,report='reports/Report_materials_20261204.zip')
    finally:
        STOP.set()
        for handle in HANDLES:handle.flush();handle.close()
if __name__=='__main__':
    try:main()
    except BaseException as exc:state('failed',error=str(exc));traceback.print_exc();raise
