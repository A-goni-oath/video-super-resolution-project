"""Read progress without importing PyTorch or modifying experiment results."""
import os as _release_os
from pathlib import Path
import json,sqlite3,ctypes
P=Path(__file__).resolve().parents[1];M=P/'metrics/hpc_samples'
def read(name):
    try:return json.loads((M/name).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}
def main():
    state=read('suite_state.json');pid=state.get('pid');alive=False
    if pid:
        kernel=ctypes.windll.kernel32;kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x1000,False,pid)
        if handle:
            code=ctypes.c_ulong();kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code));alive=code.value==259;kernel.CloseHandle(ctypes.c_void_p(handle))
    result={'coordinator_alive':alive,'suite':state,'gpu':read('gpu_progress.json'),'tecogan':read('tecogan_progress.json'),'evaluation':read('evaluation_progress.json')}
    if (M/'scores.sqlite').is_file():
        db=sqlite3.connect('file:'+str(M/'scores.sqlite')+'?mode=ro',uri=True)
        result['coverage']=[{'dataset':ds,'method':method,'clips':n,'scored_frames':frames} for ds,method,n,frames in db.execute("SELECT dataset,method,COUNT(*),SUM(n) FROM scores WHERE method!='GT' GROUP BY dataset,method")]
        db.close()
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
