"""Verify released checkpoint mapping, metric tables and encoded deliverables."""
import os as _release_os
from pathlib import Path
import ast,csv,hashlib,json,math,zipfile
import torch
P=Path(__file__).resolve().parents[1]
M=P/'metrics/direction_c_basicvsrpp'
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    cm=json.loads((P/'downloads/basicvsrpp/conversion_manifest.json').read_text())
    source=P/'downloads/basicvsrpp/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth'
    converted=P/'downloads/basicvsrpp/BasicVSRPP_REDS4_BasicSR.pth'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==cm['source_sha256']=='db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549'
    assert hashlib.sha256(converted.read_bytes()).hexdigest()==cm['converted_sha256']
    original=torch.load(source,map_location='cpu',weights_only=False)['state_dict']
    params=torch.load(converted,map_location='cpu',weights_only=False)['params']
    assert len(cm['mapping'])==len(params)==274 and cm['strict_load'] and cm['deformable_alignment_branches']==4
    for item in cm['mapping']:assert torch.equal(original[item['source']],params[item['target']])
    full=rows(M/'all_methods_with_basicvsrpp.csv');formal=rows(M/'overall_400frames.csv')
    assert len(full)==len({r['method'] for r in full})==19 and len(formal)==5
    for r in formal:
        assert int(r['frame_count'])==400 and int(r['temporal_pair_count'])==396
        assert all(math.isfinite(float(r[k])) for k in ('psnr','ssim','lpips','fid','tlpips','gt_twe','warp_mae'))
    audit=json.loads((M/'audit.json').read_text());assert audit['protected_core_mismatch_frames']==[]
    video=json.loads((P/'videos/direction_c_basicvsrpp/video_manifest.json').read_text())
    assert len(video)==96
    for item in video:
        assert (P/item['file']).stat().st_size>0
        assert int(item['probe']['nb_frames'])==item['frames']
    with zipfile.ZipFile(P/'direction_c_processed_videos_20261123.zip') as z:
        assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.mp4')])==96
    scripts=['src/basicvsrpp_course.py','src/direction_c_basicvsrpp.py','metrics/fid_direction_c_basicvsrpp.py','metrics/summarize_direction_c_basicvsrpp.py','visualization/make_direction_c_basicvsrpp.py','metrics/package_writeup_handoff.py']
    for file in scripts:ast.parse((P/file).read_text(encoding='utf-8'))
    result={'checkpoint_sha256_verified':True,'unchanged_generator_tensors_verified':274,'strict_load':True,'cuda_alignment_branches':4,'master_methods':19,'formal_methods':5,'formal_frames':400,'formal_temporal_pairs':396,'protected_core_mismatch_frames':0,'encoded_videos_verified':96,'video_archive_crc_verified':True,'scripts_syntax_checked':scripts,'scope':'REDS400; two wild clips; fixed twelve Vimeo septuplets. No public publishing or report submission.'}
    (M/'delivery_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
