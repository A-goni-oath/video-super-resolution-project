import os as _release_os
from env import *
import numpy as np,torch,lpips
from fusion_core import *
def main():
    torch.set_num_threads(4);torch.manual_seed(2404);checks={}
    image=torch.arange(16,dtype=torch.float32,device='cuda').reshape(1,4,4);flow=torch.zeros(2,4,4,device='cuda');flow[0]=1
    warped,inside=warp(image,flow);assert torch.equal(warped[:,:,:-1],image[:,:,1:]);assert not inside[:,:,-1].any();checks['target_to_source_warp_sign']=True
    up=upscale_flow(torch.ones(2,4,4,device='cuda'),16,16);assert torch.allclose(up,torch.full_like(up,4.));checks['LR_to_HR_displacement_times_four']=True
    b=torch.rand(2,3,64,64,device='cuda');g=torch.rand_like(b);y=torch.rand_like(b)
    a=oracle_alpha(b,g,y);h=blend(b,g,a);assert torch.all((h-y).square().sum(1)<=(b-y).square().sum(1)+1e-6);assert torch.isfinite(oracle_alpha(b,b,y)).all();assert not oracle_alpha(b,b,y).any();checks['oracle_minimizes_shared_RGB_MSE_and_handles_zero_denominator']=True
    net=FusionNet().cuda();features=torch.rand(2,29,64,64,device='cuda');lossnet=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    alpha=net(features);prediction=blend(b,g,alpha);loss=lossnet(prediction*2-1,y*2-1).mean();loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters());assert all(p.grad is None and not p.requires_grad for p in lossnet.parameters());checks['LPIPS_frozen_but_fusion_gradient_preserved']=True
    with torch.no_grad():
        net.head.weight.zero_();net.head.bias.fill_(-30);assert not net(features).any();assert torch.equal(blend(b,g,net(features)),b)
        net.head.bias.fill_(30);assert (net(features)==1).all();checks['exact_BasicVSR_fallback_and_no_035_cap']=True
    from metrics_core import quality
    from basicsr.metrics.psnr_ssim import calculate_psnr,calculate_ssim
    rng=np.random.default_rng(2404);gt=rng.integers(0,256,(64,80,3),dtype=np.uint8);sr=np.clip(gt.astype(np.int16)+rng.integers(-20,21,gt.shape),0,255).astype(np.uint8)
    ps,ss=quality([sr],gt)
    assert abs(ps[0]-calculate_psnr(sr,gt,0,test_y_channel=False))<1e-9
    assert abs(ss[0]-calculate_ssim(sr,gt,0,test_y_channel=False))<1e-9
    checks['GPU_quality_matches_BasicSR_RGB_crop0']=True
    from metrics_core import lpips_scores,perceptual_features,perceptual_distances
    aa=[rng.integers(0,256,(128,160,3),dtype=np.uint8) for _ in range(3)];bb=[rng.integers(0,256,(128,160,3),dtype=np.uint8) for _ in range(3)]
    direct=lpips_scores(lossnet,aa,bb);encoded=perceptual_features(lossnet,aa+bb);cached=perceptual_distances(lossnet,encoded[:3],encoded[3:]);assert np.max(np.abs(np.array(direct)-cached))<1e-6
    checks['reused_LPIPS_features_match_direct_network_to_1e_minus6']=True
    arr=rng.integers(0,256,(64,80,3),dtype=np.uint8);height,width=arr.shape[:2];yy,xx=np.mgrid[:height,:width].astype(np.float32)
    expected=cv2.remap(arr.astype(np.float32)/255,xx-1.5,yy-1.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);expected=np.rint(expected.clip(0,1)*255)
    actual=register_g(torch.from_numpy(arr.transpose(2,0,1).copy()).cuda().float()/255).permute(1,2,0).cpu().numpy()*255
    assert np.abs(expected-actual).max()<1.01 and np.abs(expected-actual).mean()<.03
    checks['fixed_G_registration_matches_independent_OpenCV_translation']=True
    write_json(ROOT/'reports/core_tests.json',checks);print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
