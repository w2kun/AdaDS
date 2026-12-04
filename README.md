<div align="center">

<h1>Metric Depth Estimation from Arbitrarily Degraded<br>Low-Resolution Depth Prompts</h1>

<div>
    <a href='https://w2kun.github.io' target='_blank'>Kun Wang</a><sup>1</sup>&emsp;
    <a href='https://scholar.google.com.hk/citations?hl=zh-CN&user=eIZeK58AAAAJ' target='_blank'>Yun Zhu</a><sup>2</sup>&emsp;
    <a href='https://panzhous.github.io/' target='_blank'>Pan Zhou</a><sup>3</sup>&emsp;
    <a href='https://na-z.github.io/' target='_blank'>Na Zhao</a><sup>1</sup>
</div>

<div>
    <sup>1</sup>Singapore University of Technology and Design<br>
    <sup>2</sup>Nanjing University of Science and Technology&emsp;<sup>3</sup>Singapore Management University
</div>

<div>
    <h4 align="center">
        <a href="https://arxiv.org/abs/2602.09510" target='_blank'>NeurIPS 2026</a>
    </h4>
</div>
</div>

## Abstract
<div align="center">
<div style="text-align:center">
<img src="assets/fig1.jpg" width="100%">
</div>

<div align="justify">
<strong>We propose AdaDS, an Adaptive Diffusion Sampling framework for prompted metric depth estimation, which estimates high-resolution metric depth from an image and an arbitrarily degraded low-resolution depth prompt. This setting is commonly studied as depth super-resolution, where existing methods typically regress depth directly without an explicit prior over high-quality depth, and thus often produce artifacts under severe or unseen degradations. In contrast, AdaDS exploits the contraction property of Gaussian smoothing: as noise accumulates in the forward diffusion process, the noisy distributions of degraded prompts and their high-quality counterparts converge toward an isotropic Gaussian prior, while the prompt content is gradually erased. Accordingly, AdaDS refines the prompt and estimates its uncertainty to adaptively select a starting timestep, and injects learned noise to place the intermediate sample in a high-density region of the depth distribution learned by a pre-trained diffusion model. Denoising from this sample yields high-quality depth with fine-grained details and corrects residual errors, even under imperfect prompt refinement. Experiments on real-world and synthetic benchmarks demonstrate its superior zero-shot generalization and robustness to diverse degradations.</strong>

---
</div>
</div>

## Environment
Our code has been tested in the following environment:

```
python==3.13
torch==2.11.0
diffusers==0.38.0
timm==1.0.27
safetensors==0.8.0
```

Install the dependencies with `pip install -r requirements.txt`.

## Model Weights

Download the AdaDS weights from [Hugging Face](https://huggingface.co/w2kun/AdaDS) and put them at `checkpoints/adads.safetensors`. The pre-trained
Marigold-LCM VAE and UNet are downloaded automatically from
[prs-eth/marigold-depth-lcm-v1-0](https://huggingface.co/prs-eth/marigold-depth-lcm-v1-0) on first use.

## Inference

Use the following command to estimate high-resolution metric depth from an RGB image and a low-resolution depth prompt:

```
python infer.py --image RGB_PATH --depth DEPTH_PATH --output OUTPUT_PATH
```

The depth prompt can be a `.npy` file in meters or a 16-bit PNG in millimeters (use `--depth_scale` for other units).
The prompt can have any resolution, but it must be dense, i.e., all values must be valid (finite and > 0).
AdaDS predicts the depth map at the resolution of the RGB image and saves it as a `.npy` file in meters.

AdaDS can also be used in Python:

```python
from adads import AdaDS

model = AdaDS.from_pretrained("checkpoints/adads.safetensors").cuda()
# rgb: (B, 3, H, W) in [-1, 1]; depth_lr: (B, 1, h, w) in meters, all values valid
depth = model(rgb, depth_lr)  # (B, 1, H, W) in meters
```

## Citation

If you find our work useful in your research, please consider citing our paper:

```
@inproceedings{wang2026adads,
  title     = {Metric Depth Estimation from Arbitrarily Degraded Low-Resolution Depth Prompts},
  author    = {Wang, Kun and Zhu, Yun and Zhou, Pan and Zhao, Na},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
