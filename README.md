# APTOS 2019 Blindness Detection

Diabetic retinopathy (DR) severity grading from retinal fundus photographs, based on the
[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) Kaggle
competition dataset. Given a fundus image, the model predicts the severity of DR on a 5-point
ordinal scale:

| Class | Label |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

![One example per severity class](assets/sample_classes.png)

The classes are heavily imbalanced (most images are "No DR"), which is why the training
pipelines use class-weighted loss / stratified splits:

![Class distribution](assets/class_distribution.png)

## Repository contents

| File | Description |
|---|---|
| `01_baseline_resnet34.ipynb` | Baseline model: ImageNet-pretrained ResNet34 with a custom classification head, class-weighted cross-entropy loss, trained with plain SGD. |
| `02_convnextv2_training.ipynb` | Main pipeline: Ben Graham fundus preprocessing, heavy augmentation, ConvNeXt V2-Base classifier, trained with AdamW + cosine annealing + automatic mixed precision. |
| `LICENSE` | MIT license. |

The raw dataset (`aptos2019-blindness-detection/`) and the Python virtual environment
(`eyesenv/`) are **not** committed to this repository — see [Setup](#setup) below.

## How the pipeline works

### 1. Preprocessing — Ben Graham method

Fundus photographs vary a lot in illumination, black border size, and color balance across
cameras/clinics. Both notebooks (the second one more thoroughly) apply the preprocessing method
popularized by Ben Graham in the original 2015 Kaggle DR competition:

1. **Crop black borders** — threshold the image to find where actual retina content starts and
   crop away the surrounding black margin (`crop_image_from_gray`).
2. **Resize** to a fixed square resolution (384px in the ConvNeXtV2 pipeline).
3. **Local contrast enhancement** — subtract a heavily Gaussian-blurred copy of the image from
   itself (`cv2.addWeighted(img, 4, blurred, -4, 128)`). This suppresses large-scale lighting
   variation and boosts local contrast, making small lesions (microaneurysms, hemorrhages,
   exudates) much more visible.
4. **Circular mask crop** — fundus images are circular; a circular mask removes any residual
   corner artifacts left after the border crop.

![Before and after Ben Graham preprocessing](assets/preprocessing_before_after.png)

Notice how the hard exudates (the bright yellow-white deposits) barely stand out in the raw
image but become sharply defined after preprocessing — this is exactly the kind of signal the
model needs to pick up on to grade severity correctly.

### 2. Augmentation

Training augmentations (via Albumentations) include horizontal/vertical flips, random 90°
rotation, shift/scale/rotate, optical/grid distortion, Gaussian noise/blur, and brightness/
contrast/hue jitter. Fundus images have no canonical "up" orientation and no fixed color
calibration across cameras, so aggressive geometric and color augmentation is a good match for
this domain and helps counter the dataset's small size (~3.6k training images).

### 3. Model — ConvNeXt V2

The main pipeline uses **`convnextv2_base.fcmae_ft_in22k_in1k`** from
[`timm`](https://github.com/huggingface/pytorch-image-models).

**What ConvNeXt V2 is.** It's a pure convolutional network — no self-attention — that is a
direct evolution of two prior ideas:

- **ConvNeXt (v1, 2022)** took a standard ResNet and modernized it by adopting design choices
  popularized by Vision Transformers: a "patchify" stem, large depthwise convolutions (7×7)
  instead of small dense ones, an inverted bottleneck (expand → depthwise conv → project, like a
  transformer's MLP block), LayerNorm instead of BatchNorm, and GELU instead of ReLU. The result
  matched or beat Swin Transformers on ImageNet while staying a plain CNN.
- **ConvNeXt V2 (2023)** adds two things on top of that:
  1. **Global Response Normalization (GRN)** — a lightweight layer inserted in each block that
     normalizes each channel's activation relative to the *global* (spatial) activation
     statistics of all channels. This directly counteracts "feature collapse", a failure mode
     where many channels in a CNN learn redundant, highly-correlated features. GRN pushes
     channels to specialize, which noticeably helps when the network is pretrained with masked
     image modeling (below).
  2. **Fully Convolutional Masked Autoencoder (FCMAE) pretraining** — instead of (or in addition
     to) standard supervised ImageNet training, the backbone is first pretrained
     self-supervised: random patches of the input are masked out, and the network has to
     reconstruct them. This is the same idea as Masked Autoencoders (MAE) used for ViTs, adapted
     to convnets using sparse convolutions so masked regions don't leak information through
     dense conv kernels. The suffix in the model name, `fcmae_ft_in22k_in1k`, means: pretrained
     with FCMAE, then fine-tuned on ImageNet-22k, then fine-tuned again on ImageNet-1k — a
     strong, general-purpose feature extractor before it ever sees a single retina image.

**How this differs from the baseline (ResNet34) and from Vision Transformers:**

| | ResNet34 (baseline) | Vision Transformer / Swin | ConvNeXt V2 (main pipeline) |
|---|---|---|---|
| Core operation | Small dense 3×3 convolutions | Self-attention (global or windowed) | Large depthwise convolutions (7×7) + pointwise MLP |
| Inductive bias | Strong locality/translation equivariance | Weak — must learn spatial structure from data | Strong locality/translation equivariance |
| Normalization | BatchNorm | LayerNorm | LayerNorm + Global Response Normalization |
| Pretraining | Supervised ImageNet-1k | Supervised or self-supervised (varies) | Self-supervised masked-image modeling (FCMAE) + supervised fine-tune |
| Data efficiency | Good on small datasets | Needs large data / heavy regularization to be competitive | Good on small datasets (keeps conv inductive bias) while matching transformer-level accuracy |

For a dataset the size of APTOS (~3.6k labeled images), the convolutional inductive bias matters:
it means the network doesn't have to *learn* that nearby pixels are related — that's built in —
so it needs less data to generalize than a comparable ViT/Swin model would. ConvNeXt V2 gets the
accuracy benefits transformers popularized (better pretraining objectives, GRN-driven feature
diversity) without giving up that sample efficiency, which is why it's used here instead of both
the plain ResNet baseline and a transformer-based alternative.

### 4. Training & evaluation

- **Optimizer**: AdamW with weight decay, cosine-annealed learning rate.
- **Mixed precision (AMP)**: forward/backward passes run in float16 where safe, which roughly
  halves activation memory — needed to fit `convnextv2_base` at 384px on consumer GPUs with
  limited VRAM (e.g. 6GB).
- **Metric**: Quadratic Weighted Kappa (QWK), the competition's own metric. Unlike plain
  accuracy, QWK penalizes predictions in proportion to how far they are from the true class
  (e.g. predicting "Proliferative DR" for a true "No DR" case is penalized far more than
  predicting "Mild"), which matches the ordinal, severity-graded nature of the labels.
- Best-QWK checkpoints are saved to `best_convnextv2_aptos.pth` (not committed — see
  `.gitignore`).

## Setup

1. Download the dataset from
   [Kaggle](https://www.kaggle.com/c/aptos2019-blindness-detection/data) and place it at:
   ```
   aptos2019-blindness-detection/
     train.csv
     test.csv
     sample_submission.csv
     train_images/
     test_images/
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv eyesenv
   eyesenv\Scripts\activate        # Windows
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126  # match your CUDA version
   pip install timm albumentations opencv-python pandas numpy scikit-learn tqdm
   ```
3. Open `02_convnextv2_training.ipynb` and run all cells.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
