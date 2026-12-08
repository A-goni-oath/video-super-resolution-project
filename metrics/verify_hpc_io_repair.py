"""Verify a Windows file-sharing fix and migrate its I/O-only code fingerprint."""
import os as _release_os
from pathlib import Path
import ast,ctypes,hashlib,json,sqlite3,threading
from hpc_atomic_io import write_progress,replace_export,_blocked_until
P=Path(__file__).resolve().parents[1];M=P/'metrics/hpc_samples';B=M/'repair_20261125'
class NormalizeIO(ast.NodeTransformer):
    def visit_FunctionDef(self,node):
        if node.name=='atomic_json':node.body=[ast.Pass()];return node
        return self.generic_visit(node)
    def visit_ImportFrom(self,node):return None if node.module=='hpc_atomic_io' else node
    def visit_Expr(self,node):
        call=node.value
        if isinstance(call,ast.Call):
            old=isinstance(call.func,ast.Attribute) and call.func.attr=='replace' and ast.unparse(call.func.value)=='temp' and [ast.unparse(a) for a in call.args]==['out / dest']
            new=isinstance(call.func,ast.Name) and call.func.id=='replace_export' and [ast.unparse(a) for a in call.args]==['temp','out / dest']
            if old or new:return ast.Expr(value=ast.Constant(value='METADATA_EXPORT_REPLACE'))
        return self.generic_visit(node)
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    old=(B/'evaluate_hpc_samples.py').read_bytes();new=(P/'metrics/evaluate_hpc_samples.py').read_bytes()
    assert ast.dump(NormalizeIO().visit(ast.parse(old)),include_attributes=False)==ast.dump(NormalizeIO().visit(ast.parse(new)),include_attributes=False),'Changes extend beyond the two allowed file-I/O operations'
    kernel=ctypes.windll.kernel32
    kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
    kernel.CreateFileW.restype=ctypes.c_void_p;kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    folder=P/'tmp/hpc_io_repair_test';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'evaluation_progress.json';assert write_progress(target,{'value':0})
    def lock(path):
        handle=kernel.CreateFileW(str(path.resolve()),0x80000000,3,None,3,0x80,None)
        assert handle not in (None,ctypes.c_void_p(-1).value);return handle
    handle=lock(target);timer=threading.Timer(.2,lambda:kernel.CloseHandle(handle));timer.start()
    assert write_progress(target,{'value':1});timer.join();assert json.loads(target.read_text())['value']==1
    handle=lock(target)
    try:assert write_progress(target,{'value':2}) is False
    finally:kernel.CloseHandle(handle)
    assert json.loads(target.read_text())['value']==1
    _blocked_until.pop(str(target),None);assert write_progress(target,{'value':2})
    csv=folder/'export.csv';temp=folder/'export.tmp';csv.write_text('old');temp.write_text('new');handle=lock(csv)
    try:assert replace_export(temp,csv) is False
    finally:kernel.CloseHandle(handle)
    assert csv.read_text()=='old' and temp.read_text()=='new'
    _blocked_until.pop(str(csv),None);assert replace_export(temp,csv) and csv.read_text()=='new'
    protocol=json.loads((M/'evaluation_protocol.json').read_text(encoding='utf-8'))
    assert protocol['code_sha256']['metrics/evaluate_hpc_samples.py']==digest(old)
    db=sqlite3.connect(M/'scores.sqlite',timeout=60)
    assert db.execute('PRAGMA quick_check').fetchall()==[('ok',)]
    signature=digest(json.dumps(protocol,sort_keys=True).encode())
    assert db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()[0]==signature
    counts=db.execute('SELECT dataset,COUNT(*) FROM scores GROUP BY dataset').fetchall()
    protocol['code_sha256']['metrics/evaluate_hpc_samples.py']=digest(new)
    new_signature=digest(json.dumps(protocol,sort_keys=True).encode())
    with db:db.execute("UPDATE metadata SET value=? WHERE key='signature'",(new_signature,))
    assert counts==db.execute('SELECT dataset,COUNT(*) FROM scores GROUP BY dataset').fetchall()
    (M/'evaluation_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    audit={'date':'2026-11-25','cause':'Windows WinError5 while replacing progress JSON; scores had already committed','transient_lock_retry_test':True,'persistent_monitoring_lock_nonfatal_test':True,'locked_CSV_keeps_snapshot_for_retry_test':True,'AST_equivalent_except_progress_and_export_IO':True,'old_evaluator_sha256':digest(old),'new_evaluator_sha256':digest(new),'io_helper_sha256':digest((P/'metrics/hpc_atomic_io.py').read_bytes()),'preserved_score_records_by_dataset':counts,'database_quick_check':'ok','only_database_mutation':'metadata.signature; no scores or FID values changed','protocol_migration_reason':'I/O-only fix, no model, routing, image, metric, split or numerical expression changes'}
    (M/'io_repair_20261125.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2),flush=True)
if __name__=='__main__':main()
