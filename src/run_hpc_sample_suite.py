"""Persistent coordinator: cache both datasets, evaluate main methods then ablations."""
import os as _release_os
from pathlib import Path
import sys,subprocess,time,json,os,traceback,hashlib,msvcrt
P=Path(__file__).resolve().parents[1];M=P/'metrics/hpc_samples'
PY=Path(_release_os.environ.get('VSR_TORCH_PYTHON',sys.executable));TF=Path(_release_os.environ['VSR_TECOGAN_PYTHON'])
def state(stage,**kw):
    sys.path.insert(0,str(P/'metrics'))
    from hpc_atomic_io import write_progress
    value={'state':'running','stage':stage,'pid':os.getpid(),'updated_unix':time.time(),**kw}
    write_progress(M/'suite_state.json',value);print(json.dumps(value),flush=True)
def run(args):
    subprocess.run([str(PY),'-u',*args],cwd=P,check=True)
def main():
    M.mkdir(parents=True,exist_ok=True)
    lock=(M/'suite.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        print('An HPC sample suite is already running; leaving its state unchanged.',flush=True);return
    manifest=M/'dataset_manifest.json'
    if not manifest.is_file():run(['metrics/hpc_sample_manifest.py'])
    run(['metrics/hpc_sample_registry.py'])
    signature=(M/'dataset_manifest.sha256').read_text().strip();marker=P/'results/hpc_samples/cache/manifest.sha256';marker.parent.mkdir(parents=True,exist_ok=True)
    if marker.exists() and marker.read_text().strip()!=signature:raise RuntimeError('Dataset bytes changed; refusing stale inference cache')
    marker.write_text(signature,encoding='utf-8')
    registry_hash=hashlib.sha256((M/'experiment_registry.json').read_bytes()).hexdigest();weights_marker=marker.with_name('registry.sha256')
    if weights_marker.exists() and weights_marker.read_text().strip()!=registry_hash:raise RuntimeError('Checkpoints/settings changed; refusing stale network cache')
    weights_marker.write_text(registry_hash,encoding='utf-8')
    log=(M/'tecogan_worker.log').open('a',encoding='utf-8')
    worker=subprocess.Popen([str(TF),'-u','src/hpc_tecogan_worker.py','--no-reuse'],cwd=P,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        state('neural_inference',tecogan_pid=worker.pid)
        run(['src/hpc_sample_inference.py','--datasets','REDS-sample'])
        state('waiting_for_reds_tecogan',tecogan_pid=worker.pid)
        reds=json.loads(manifest.read_text(encoding='utf-8'))['clips'][:30]
        while any(not (P/'results/hpc_samples/cache/REDS-sample/TecoGAN'/(c['clip']+'.npz')).is_file() for c in reds):
            if worker.poll() is not None:raise RuntimeError('TecoGAN worker stopped before REDS inference completed')
            time.sleep(5)
        state('evaluate_main_19_reds')
        run(['metrics/evaluate_hpc_samples.py','--datasets','REDS-sample','--all-experiments','--phase','main'])
        state('neural_inference_vimeo',tecogan_pid=worker.pid)
        run(['src/hpc_sample_inference.py','--datasets','Vimeo-LR'])
        state('waiting_for_tecogan',tecogan_pid=worker.pid)
        if worker.wait()!=0:raise RuntimeError('TecoGAN worker failed; inspect tecogan_worker.log')
        state('evaluate_main_19_vimeo')
        run(['metrics/evaluate_hpc_samples.py','--datasets','Vimeo-LR','--all-experiments','--phase','main'])
        selection_path=M/'run_selection.json'
        selection=json.loads(selection_path.read_text(encoding='utf-8')) if selection_path.exists() else {}
        if selection.get('run_ablations',False):
            state('evaluate_remaining_30_ablations')
            run(['metrics/evaluate_hpc_samples.py','--all-experiments','--phase','ablations'])
            state('complete',state='complete',scope='all_49')
        else:
            state('main_19_complete',state='complete',scope='main_19_both_datasets',ablations='deferred_by_user')
    finally:
        if worker.poll() is None:worker.terminate();worker.wait()
        log.close()
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state('failed',state='failed',error=str(exc));traceback.print_exc();raise
