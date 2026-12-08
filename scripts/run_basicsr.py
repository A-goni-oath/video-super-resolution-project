"""Resolve YAML placeholders into an ignored runtime file and run vendored BasicSR."""
import os as _release_os
from pathlib import Path
import os,sys,subprocess
ROOT=Path(__file__).resolve().parents[1]
if len(sys.argv)!=3 or sys.argv[1] not in ['test','train']:raise SystemExit('Usage: python scripts/run_basicsr.py test|train relative/config.yml')
config=ROOT/sys.argv[2]
text=config.read_text(encoding='utf-8')
text=text.replace('${VSR_PROJECT_ROOT}',ROOT.as_posix()).replace('${VSR_DATA_ROOT}',Path(os.environ.get('VSR_DATA_ROOT',ROOT.parent/'project1_video_sr')).as_posix())
out=ROOT/'runtime'/config.name;out.parent.mkdir(exist_ok=True);out.write_text(text,encoding='utf-8')
env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'third_party/BasicSR')+os.pathsep+env.get('PYTHONPATH','')
subprocess.run([sys.executable,str(ROOT/f'third_party/BasicSR/basicsr/{sys.argv[1]}.py'),'-opt',str(out)],cwd=ROOT/'third_party/BasicSR',env=env,check=True)
