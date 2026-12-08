"""Best-effort monitoring/export writes; SQLite remains the source of scores.

Windows readers can temporarily deny replacement of an otherwise writable file.
Retry those sharing/access errors without aborting an expensive evaluation.
"""
import os as _release_os
import json,os,sys,time
from pathlib import Path
_blocked_until={}
def replace_export(temp,target):
    temp,target=Path(temp),Path(target);key=str(target)
    if time.monotonic()<_blocked_until.get(key,0):return False
    for attempt in range(10):
        try:
            temp.replace(target);_blocked_until.pop(key,None);return True
        except PermissionError:
            time.sleep(min(.025*2**attempt,.2))
    _blocked_until[key]=time.monotonic()+30
    print('File busy; skipped monitoring/CSV replacement, committed SQLite scores are retained: '+key,file=sys.stderr,flush=True)
    return False
def write_progress(path,value):
    path=Path(path);key=str(path)
    if time.monotonic()<_blocked_until.get(key,0):return False
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    for attempt in range(10):
        try:
            temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
            return replace_export(temp,path)
        except PermissionError:time.sleep(min(.025*2**attempt,.2))
    _blocked_until[key]=time.monotonic()+30
    print('Progress file busy; continuing evaluation using committed SQLite scores: '+key,file=sys.stderr,flush=True)
    return False
