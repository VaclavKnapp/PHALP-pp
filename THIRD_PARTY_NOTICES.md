# Third-party code, models and data

PHALP++'s own source code is MIT-licensed (`LICENSE`).  Running it downloads or uses the components below, each under
its own terms.  **Several of them are not licensed for commercial use, and one (Ultralytics YOLO) is AGPL-3.0.**  You are
responsible for complying with every licence that applies to your use; this list is a summary, not legal advice.

## Code included in this repository

| path | origin | licence |
|---|---|---|
| `phalppp/phalp/` | [PHALP](https://github.com/brjathu/PHALP) (Rajasegaran et al., CVPR 2022), modified for PHALP++ | MIT, Copyright (c) 2022 University of California, Berkeley |
| `phalppp/phalp/external/deep_sort_/` | derived from [deep_sort](https://github.com/nwojke/deep_sort) (Wojke et al.) via PHALP | upstream deep_sort is **GPL-3.0**; these files were distributed by PHALP inside its MIT repository. Check compatibility before redistributing in a closed product. |
| `phalppp/phalp/configs/cascade_mask_rcnn_vitdet_h_75ep.py` | [detectron2](https://github.com/facebookresearch/detectron2) ViTDet config (via PHALP) | Apache-2.0 |
| `phalppp/third_party/clipreid_clip_model.py` | [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) `model/clip/model.py`, itself from [OpenAI CLIP](https://github.com/openai/CLIP) | MIT (texts below) |

## Models used at inference (downloaded by `scripts/download_weights.py`, never committed)

| component | source | licence / terms |
|---|---|---|
| YOLO11x-seg person detector | [Ultralytics](https://github.com/ultralytics/ultralytics) (`ultralytics` package + `yolo11x-seg.pt`) | **AGPL-3.0** (or an Ultralytics Enterprise licence). Using it in a network service or distributing a product that includes it triggers AGPL obligations. `detector.name=vitdet_h` (detectron2, Apache-2.0) is the alternative. |
| InsightFace `antelopev2` (SCRFD-10G face detector, 5-point landmarks; its ArcFace head is unused when `facefix.recognizer=adaface`) | [InsightFace](https://github.com/deepinsight/insightface) model zoo | code MIT; **the pretrained models are for non-commercial research purposes only** (InsightFace model-zoo terms) |
| AdaFace IR-101 (WebFace12M) face recogniser | [CVLface](https://github.com/mk-minchul/CVLface), Hugging Face `minchul/cvlface_adaface_ir101_webface12m` | code MIT; the model card asks users to follow the licence of the training data (WebFace260M/12M: **non-commercial research**) |
| CLIP ViT-B/16 | [OpenAI CLIP](https://github.com/openai/CLIP) | MIT |
| CLIP-ReID ViT-B/16 SIE+OLP (MSMT17) | [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) authors' release | code MIT; weights trained on MSMT17, whose terms restrict use to **non-commercial research** |
| TransNetV2 shot detector | [TransNetV2](https://github.com/soCzech/TransNetV2) via [`transnetv2-pytorch`](https://github.com/allenday/transnetv2_pytorch) (weights bundled in the package) | MIT |
| HMAR + pose predictor checkpoints and 3-D assets | PHALP release (`https://www.cs.utexas.edu/~pavlakos/phalp/`) | distributed by the PHALP authors with their MIT code; trained on third-party datasets |
| SMPL neutral body model | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) | **SMPL Model licence: non-commercial scientific research only, registration required**; not downloaded automatically |
| `smplx` Python package | [vchoutas/smplx](https://github.com/vchoutas/smplx) | its own licence (Max Planck, **non-commercial research**) |
| PHALP++ memory reader (`bank_attn.pt`) and appearance PCA (`appe_pca_clipreid.npz`) | this project | released with the code; trained on tracker outputs for Hannah, TBBT, CHIRLA, PersonPath22, PoseTrack18, DanceTrack, MOT17/20, SportsMOT and AVA clips, whose dataset licences mostly restrict use to research |

Optional: detectron2 (Apache-2.0) for `detector.name=vitdet_h` (ViTDet-H weights: Apache-2.0, COCO-trained); PySceneDetect
(BSD-3-Clause) for `shots.name=pyscenedetect_adaptive`; pyrender (MIT) for PHALP's mesh rendering; timm (Apache-2.0) for the
`clip_b16` / `dinov2_b14` appearance ablations.  Benchmark baselines (`baselines/`) and datasets (`eval/`) list their own terms.

## Licence texts of vendored MIT code

### CLIP-ReID
```
MIT License

Copyright (c) 2023 Syliz517

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### OpenAI CLIP
```
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### PHALP
```
MIT License

Copyright (c) 2022, University of California, Berkeley

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
