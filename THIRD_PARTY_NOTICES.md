# Third-party and media notices

- **BasicSR**: https://github.com/XPixelGroup/BasicSR, source commit `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a`. License: Apache2.0, retained in `third_party/BasicSR/LICENSE.txt`. Snapshot retains local compatibility changes. No upstream repository history, downloaded checkpoints or data is bundled.
- **TecoGAN**: https://github.com/thunil/TecoGAN, source commit `bc747a4651c1e08bd0a73bed08c4cb9fac99b4d5`. License: Apache2.0, retained in `third_party/TecoGAN/LICENSE`. Uses original TF1 inference rather than an approximate TF2/PyTorch conversion.
- **BasicVSR++**: https://github.com/ckkelvinchan/BasicVSR_PlusPlus. Official model files are downloaded from OpenMMLab; parameter-name conversion retains all274 generator tensors. Original checkpoint/model conditions still apply.
- **YuNet / PP-OCRv3**: OpenCV model publishers, detector licenses retained in `downloads/opencv_detectors/`. Detection models are separately downloaded. Earlier MSER candidates are not full OCR recognition.
- **Haar cascade**: OpenCV `haarcascade_frontalface_default.xml`, original file attribution retained.
- **REDS / Vimeo**: benchmark names identify original dataset owners. Only representative research comparison figures and statistics are included, not full datasets. Obtain data under original/course terms.
- **Nighttime stock footage**: *Street Footage Of People Walking At Night*, George Morina, Pexels, https://www.pexels.com/video/street-footage-of-people-walking-at-night-3405791/. Local source was downloaded2026-11-21 and recorded as free-to-use on the source page; consult current Pexels license for reuse. Attribution does not imply creator endorsement. Stock footage is not self-recorded and does not itself satisfy the course self-filming requirement.
- **Self-recorded example**: retained separately from the downloaded footage. It uses synthetic downsampling in the recorded experiment; it is not a native sensor-raw benchmark.

No blanket project license overrides upstream software, weight, dataset or media rights. Original project contributions are shared for academic review; additional reuse permissions may be obtained from the repository owner.
