import os as _release_os
from pathlib import Path
import os,subprocess
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'downloads/wild_replacement/pexels_3405791_source.mp4'
if not src.is_file():raise SystemExit('Obtain the attributed Pexels source and place it at '+str(src))
out=ROOT/'native_wild_manual/input';out.mkdir(parents=True,exist_ok=True)
subprocess.run([os.environ.get('VSR_FFMPEG','ffmpeg'),'-hide_banner','-y','-i',str(src),'-vf',r'select=between(n\,30\,89),crop=480:272:800:840','-fps_mode','passthrough','-frames:v','60','-start_number','0',str(out/'%08d.png')],check=True)
