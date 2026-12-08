"""Run a checked-in Python entry point with portable project/data/import paths."""
import os as _release_os
from pathlib import Path
import sys,os,runpy
ROOT=Path(__file__).resolve().parents[1]
args=sys.argv[1:]
if args and args[0]=='--':args=args[1:]
if not args:raise SystemExit('Usage: python scripts/run.py -- relative/script.py [arguments]')
script=(ROOT/args[0]).resolve()
if ROOT not in script.parents:raise SystemExit('Script must be inside this checkout')
os.environ.setdefault('VSR_PROJECT_ROOT',str(ROOT))
os.environ.setdefault('VSR_DATA_ROOT',str(ROOT.parent/'project1_video_sr'))
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('VSR_TORCH_PYTHON',sys.executable)
os.environ.setdefault('VSR_TECOGAN_PYTHON',str(ROOT/'.envs/tecogan37/python.exe'))
sys.dont_write_bytecode=True
for folder in ['third_party/BasicSR','src','metrics']:sys.path.insert(0,str(ROOT/folder))
sys.path.insert(0,str(script.parent))
os.chdir(ROOT);sys.argv=[str(script),*args[1:]]
runpy.run_path(str(script),run_name='__main__')
