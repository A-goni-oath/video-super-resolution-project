"""BasicSR RGB SSIM equation with equivalent separable float64 Gaussian filters.

11x11, sigma1.5, valid interior, C1=(.01*255)^2, C2=(.03*255)^2.
This changes the convolution implementation, not the evaluated region or metric.
"""
import os as _release_os
import cv2,numpy as np
def ssim_rgb(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64)
    kernel=cv2.getGaussianKernel(11,1.5)
    def blur(x):return cv2.sepFilter2D(x,-1,kernel,kernel)[5:-5,5:-5]
    ma=blur(a);mb=blur(b);aa=ma*ma;bb=mb*mb;ab=ma*mb
    va=blur(a*a)-aa;vb=blur(b*b)-bb;cov=blur(a*b)-ab
    return float((((2*ab+6.5025)*(2*cov+58.5225))/((aa+bb+6.5025)*(va+vb+58.5225))).mean())
