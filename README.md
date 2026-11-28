# ×4 Image Super-Resolution using a CNN Autoencoder

A deep learning project for **Single Image Super-Resolution (SISR)**, reconstructing high-resolution RGB images (256 × 256) from low-resolution images (64 × 64) using a convolutional neural network.

The proposed model combines residual learning, Residual Channel Attention Blocks (RCAB), skip connections, and PixelShuffle upsampling to improve image reconstruction quality.

## 1. Project Overview

Single Image Super-Resolution aims to recover a high-resolution image from its low-resolution counterpart.

In this project, the model learns to reconstruct a **256 × 256 HR image from a 64 × 64 LR image**, using an upscaling factor of ×4.

Because low-resolution images lose fine details and spatial information, the reconstruction process is an ill-posed problem. The model learns a mapping from LR images to plausible HR images using paired training data.

### Objectives

- Reconstruct high-resolution images from low-resolution inputs.
- Learn fine details, edges, textures, and image structures.
- Improve reconstruction quality compared with bicubic interpolation.
- Evaluate the model using PSNR, SSIM, and RMSE.
- Generate predictions for unseen test images.

## 2. Dataset

The dataset contains approximately **1,200 RGB image pairs**.

| Image Type | Resolution |
|---|---|
| Low Resolution (LR) | 64 × 64 |
| High Resolution (HR) | 256 × 256 |
| Upscaling Factor | ×4 |
| Dataset Split | 90% Training / 10% Validation |

### Preprocessing

During training:

- Random HR patches of 192 × 192 pixels are extracted.
- Corresponding LR patches of 48 × 48 pixels are generated using bicubic interpolation.
- Images are converted into RGB format and normalized for neural network training.

### Data Augmentation

To improve generalization and reduce overfitting, the following transformations are applied:

- Horizontal flipping
- Vertical flipping
- Random rotations of 90°

These transformations increase the diversity of training examples without requiring additional images.

## 3. Model Architecture

The proposed architecture is a **Convolutional Autoencoder with Residual Channel Attention**.

It consists of the following components:

### Encoder

The encoder extracts image features through convolutional layers and two spatial downsampling operations.

This progressively reduces the spatial dimensions while increasing the number of feature channels.

### Bottleneck

The bottleneck processes compact feature representations using Residual Channel Attention Blocks (RCAB).

Each RCAB combines:

- Convolutional layers for feature extraction
- Residual connections to facilitate training
- Channel Attention to emphasize informative feature channels

### Decoder

The decoder reconstructs spatial information using convolutional layers and skip connections.

Skip connections transfer useful features from the encoder to corresponding decoder stages, helping preserve spatial details.

### PixelShuffle Upsampling

PixelShuffle rearranges feature channels into spatial dimensions to increase image resolution efficiently.

The model performs ×4 upsampling to reconstruct the final HR image.

### Residual Reconstruction

Instead of predicting the entire HR image directly, the network predicts a residual correction.

The LR input is first enlarged using bicubic interpolation. The model then predicts additional details and corrections.

The final reconstruction is:

**SR Image = Bicubic Upsampled Image + Predicted Residual**

This residual learning strategy simplifies the reconstruction task and helps the network focus on recovering missing details.

### Architecture Pipeline

```text
LR Image (64 × 64)
        |
        v
     Encoder
  2 Downsampling
        |
        v
   Bottleneck
   RCAB + Channel
      Attention
        |
        v
     Decoder
  Skip Connections
        |
        v
   PixelShuffle
      ×4
        |
        v
Residual Reconstruction
        |
        v
HR Image (256 × 256)
```

## 4. Training Methodology

The model is trained using supervised learning on paired LR and HR images.

### Training Configuration

| Parameter | Value |
|---|---|
| Loss Function | L1 Loss |
| Optimizer | Adam |
| Initial Learning Rate | 3 × 10⁻⁴ |
| Scheduler | Cosine Annealing |
| Number of Epochs | 600 |
| Random Batches per Epoch | 100 |
| Batch Size | 32 |
| Mixed Precision | FP16 when CUDA is available |
| Checkpoint Selection | Best Validation PSNR |

### Loss Function

The model uses Mean Absolute Error (L1 Loss):

```text
L1 = Mean(|SR - HR|)
```

L1 loss directly penalizes pixel-wise reconstruction errors and provides a stable training objective for image restoration.

### Learning Rate Scheduling

Cosine Annealing gradually adjusts the learning rate during training, allowing larger updates at the beginning and smaller updates toward the end.

### Mixed Precision

When CUDA is available, FP16 mixed-precision training is enabled to reduce memory consumption and potentially accelerate computation.

The best model checkpoint is selected based on the highest PSNR achieved on the validation set.

## 5. Evaluation Metrics

The model is evaluated using three image reconstruction metrics.

| Metric | Description | Objective |
|---|---|---|
| PSNR | Peak Signal-to-Noise Ratio | Maximize |
| SSIM | Structural Similarity Index | Maximize |
| RMSE | Root Mean Square Error | Minimize |

### PSNR

PSNR measures reconstruction quality based on the mean squared pixel error. Higher values indicate lower reconstruction error.

### SSIM

SSIM evaluates structural similarity between the reconstructed image and the ground truth, considering luminance, contrast, and structure.

### RMSE

RMSE measures the magnitude of pixel-wise reconstruction errors. Lower values indicate more accurate reconstruction.

## 6. Experimental Results

The model was evaluated on **40 validation images**.

| Method | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ |
|---|---:|---:|---:|
| Bicubic | 24.2401 | 0.7167 | 16.9975 |
| Our Model | 25.7220 | 0.7797 | 14.6883 |
| Our Model + TTA | **25.8313** | **0.7824** | **14.5256** |

### Comparison with Bicubic Interpolation

Compared with the bicubic baseline, the proposed model achieves:

- **+1.4819 dB** improvement in PSNR
- **+0.0630** improvement in SSIM
- **−2.3092** reduction in RMSE

These results demonstrate improved pixel-level accuracy and structural similarity.

## 7. Test-Time Augmentation (TTA)

Test-Time Augmentation is used to further improve reconstruction quality during inference.

The model evaluates eight transformed versions of each input:

- Four rotations
- Four corresponding horizontally flipped versions

Each prediction is transformed back to the original orientation.

The final prediction is obtained by averaging the eight reconstructed images.

TTA improves the results by:

- +0.1093 dB PSNR compared with the model without TTA
- +0.0027 SSIM
- −0.1627 RMSE

Although the improvement is moderate, TTA provides a consistent enhancement in the reported evaluation.

## 8. Test Submission

The trained model generates predictions for **20 unseen test images**.

The final predictions are saved in:

```text
submission.mat
```

The file contains the following MATLAB key:

```text
predictions
```

Output specifications:

| Property | Value |
|---|---|
| Number of Images | 20 |
| Resolution | 256 × 256 |
| Channels | 3 (RGB) |
| Shape | (20, 256, 256, 3) |
| Data Type | uint8 |

## 9. Technologies Used

- Python
- PyTorch
- NumPy
- PIL (Pillow)
- SciPy
- scikit-image
- CUDA / FP16 (when available)

## 10. Conclusion

This project demonstrates the effectiveness of a convolutional neural network for ×4 single-image super-resolution.

The proposed CNN autoencoder combines residual learning, channel attention, skip connections, and PixelShuffle upsampling to reconstruct high-resolution images.

The experimental results show that the model outperforms bicubic interpolation across all three evaluation metrics.

Test-Time Augmentation provides an additional improvement, demonstrating the benefit of combining predictions from multiple transformed views.

### Future Improvements

Potential directions for further development include:

- Deeper and wider convolutional architectures
- Perceptual loss functions
- Improved training strategies
- Larger and more diverse datasets
- More advanced image reconstruction techniques

---

**Project:** Single Image Super-Resolution ×4  
**Task:** Image Reconstruction  
**Architecture:** CNN Autoencoder + RCAB + Channel Attention  
**Upsampling:** PixelShuffle  
**Framework:** PyTorch
