# Introduction to Diffusion Models
### From noise to images, and from brain activity to what we see

**A hands-on explainer of how diffusion models (the engine behind DALL·E and Stable Diffusion) work, written as part of my cognitive-science seminar on reconstructing what people see from their brain activity.**

<p>
  <img src="img/dall-e1.png" alt="AI-generated example 1" width="150"/>
  <img src="img/dall-e2.png" alt="AI-generated example 2" width="150"/>
</p>

## About this project

This repository accompanies my seminar paper *"Brain Imaging and Computational Models: Visual Information Reconstruction in Neural Networks"* (Computational Models in Cognitive Science, The Open University of Israel, 2024). The paper reviews how **Latent Diffusion Models** were used by Takagi & Nishimoto (2023) to reconstruct high-resolution images from fMRI recordings of people looking at photos.

Here I break the model down into small, runnable pieces so the idea is easy to follow:

| Part | What you will find |
|---|---|
| **Forward process** | Adding Gaussian noise to an image step by step, in pixel space and in a compressed latent space. |
| **Reverse process** | How a neural network learns to remove that noise again. |
| **U-Net** | A from-scratch TensorFlow U-Net, the network at the heart of the reverse process, with its architecture mapped layer by layer. |

**Stack:** Python · NumPy · TensorFlow / Keras · Matplotlib · Pillow

## How diffusion works, in one picture
A diffusion model works like a sophisticated mathematical game of 'telephone'. It uses a stochastic process, where each state is solely dependent on the previous one, forming a Markov chain. In this model, information transitions from one distribution to another, akin to processes seen in non-equilibrium thermodynamics. This is similar to how ink disperses in water, starting from a localized concentration and gradually diffusing to form a more uniform distribution.

Just like ink dispersing in water, we begin by embedding the data in noise (the forward process, akin to an encoder) and then systematically recover the original information (the reverse process, similar to a decoder).



<img src="img/ink_in_water.webp" alt="Description of image 1" width="200"/>


## Forward process
During this process, Gaussian noise is progressively added to the data X over T steps, creating a sequence of increasingly noisy data representations {Xt}. This simulates a forward diffusion process where the data becomes more corrupted at each step. The result for each individual data point X can be seen in the image below, where T=10 (normally T~=1000) However, this type of algorithm might struggle with high computational costs and inefficiencies when processing high-dimensional data, as these costs scale significantly with the data's dimensionality. A solution to this can be found in Latent Diffusion Models (LDM).

See [`forward_process.py`](code/forward_process/forward_process.py) for an example of the code in action.

![alt text](img/forward_process.png)

Latent Diffusion Models (LDM) involve encoding an image into a lower-dimensional latent space, before the diffusion process, applying noise to the latent representation and thereby reducing the computational load while maintaining the integrity of data reconstruction.

See [`latent_forward_prcoess.py`](code/forward_process/latent_forward_prcoess.py) for an example of the code in action.

![alt text](img/latent_forward_process.png)

* Step 0: The latent representation of the original image, which retains most of the information from the original image but in a compressed form.
* Step 1 to Step 10: Progressive addition of noise to the latent representation. As you move from Step 1 to Step 10, the latent representation becomes increasingly noisy, leading to a loss of the original information. By Step 10, the representation appears nearly homogeneous, indicating significant information loss.

## Reverse Process
The reverse process, or decoding process, is the core mechanism of a diffusion model. This process involves iteratively removing the noise added during the forward process, effectively reversing the diffusion steps to recover the original data. Each step utilizes a neural network to predict and subtract the noise, gradually converging on the original data distribution.

U-Nets play a crucial role in this process. U-Nets have a U-shaped architecture that is symmetrical along the encoding and decoding paths. This allows the network to capture both local patterns, such as edges and textures, and more abstract features at deeper layers.

This methodology begins with the final noisy representation `Z_T` and employs a neural network model to predict the noise that must be subtracted to achieve `Z_{T-1}`. This process is continued iteratively from `Z_{T-1}` to `Z_{T-2}`, and so forth, until `Z_0` is obtained. Once `Z_0` is reached, it is decoded back into a higher-dimensional space than the latent representation, resulting in `X`, our reconstructed data.


## Implementation of U-Net in LDM
![U-net](img/unet_arch.png)


The U-Net architecture operates in three key phases: Contracting Path (Encoder), Bottleneck, and Expanding Path (Decoder). Each phase uses a combination of operations to process data:
- Convolution (Conv): Extracts features from the input using filters.
- Pooling (MaxPooling2D): Downscales feature maps to reduce spatial dimensions in the encoder.
- Upsampling (Conv2DTranspose): Upscales feature maps to restore spatial dimensions in the decoder.
- Concatenation: Combines encoder and decoder feature maps for better reconstruction.
- Final Convolution: Reduces the feature maps to the desired number of output channels.

### 1.  Contracting Path (Encoder)
- Extracts features at multiple scales and progressively reduces spatial dimensions.
1. Input Layer: Accepts the input image.
2. Conv2D: Feature extraction (applied twice per block).
3. MaxPooling2D: Downscales feature maps.
### 2.  Bottleneck
- Captures a compressed, high-level latent representation of the input data.
1. Conv2D: Feature extraction.

### 3.  Expanding Path (Decoder)
- Gradually reconstructs the input by upscaling and fusing encoder features.
1. Conv2DTranspose: Upsamples the feature maps.
2. Concatenation: Combines decoder and encoder features.
3. Final Conv2D: Outputs the reconstructed image.

We can even observe the U-shaped structure directly in the code, with the Contracting Path (Encoder) leading down, the Bottleneck in the middle, and the Expanding Path (Decoder) curving back up!

![U-net-code](img/unet_code.png)


## U-Net TensorFlow Model Summary with Path Classification

| **Layer Type**      | **Path**            | **Frequency of Use**   |
|----------------------|---------------------|-------------------------|
| **InputLayer**       | -                  | 1 Instance             |
| **Conv2D**           | Contracting Path   | 7 Applications         |
| **MaxPooling2D**     | Contracting Path   | 4 Applications         |
| **Conv2D**           | Bottleneck         | 2 Applications         |
| **Conv2DTranspose**  | Expanding Path     | 4 Applications         |
| **Concatenate**      | Expanding Path     | 4 Applications         |
| **Conv2D**           | Expanding Path     | 8 Applications         |
| **Conv2D**           | Output Layer       | 1 Instance             |
| **Activation**       | Output Layer       | 1 Instance             |

## Repository structure

```
code/
  forward_process/
    forward_process.py          # pixel-space noising, step by step
    latent_forward_prcoess.py   # the same idea in a compressed latent space
  reverse_process/
    unet.py                     # U-Net built from scratch in Keras
    reverse_process.py          # denoising experiments
  common/utils.py               # shared image helpers
  code_img/                     # generated noising snapshots (t = 1 ... 999)
img/                            # figures used in this README
unet.py, apply.py               # standalone U-Net and a small training script
```

## Run it

```bash
pip install numpy matplotlib pillow tensorflow
cd code/forward_process
python forward_process.py
```

## Reference

Takagi, Y., & Nishimoto, S. (2023). *High-resolution image reconstruction with latent diffusion models from human brain activity.* CVPR 2023.

---

Made by [Itamar Yeger](https://github.com/yegermaster). The full seminar paper is available on request.
