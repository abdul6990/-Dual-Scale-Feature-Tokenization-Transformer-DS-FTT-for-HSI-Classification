# Dual-Scale Feature Tokenization Transformer (DS-FTT) for HSI Classification

This repository contains a novel approach to Hyperspectral Image (HSI) Classification based on a **Dual-Scale Feature Module** integrated with a Vision Transformer. It is built upon the foundational concepts of the SSFTT (Spectral–Spatial Feature Tokenization Transformer) method but introduces a dual-branch architecture for significantly improved spectral-spatial feature extraction.

## 🌟 Novelty: Dual-Scale Feature Module

While traditional methods (like the original SSFTT) utilize a single convolutional pipeline for low-level feature extraction, our proposed architecture introduces a **Dual-Scale Feature Module**. This module explicitly captures both fine-grained, localized features and broader contextual information simultaneously before passing them to the transformer encoder.

### Architecture Overview

1. **Preprocessing:** 
   - The input Hyperspectral Image (e.g., Indian Pines) first undergoes Principal Component Analysis (PCA) to reduce the spectral dimension to 30 bands.
   - We then perform Patch Extraction to generate 13 × 13 spatial patches for each pixel.

2. **Dual-Scale Feature Module (Our Novelty):**
   The extracted patches are fed into two parallel branches:
   - **Small-Scale Branch:** Uses a standard 3D Convolution (`Conv3D`) followed by a 2D Convolution block to extract fine, highly localized spectral-spatial features.
   - **Large-Scale Branch:** Employs a Dilated 3D Convolution (`Dilated Conv3D`) followed by a 2D Convolution block. The dilated convolutions increase the receptive field, allowing the network to capture larger-scale, contextual features without increasing the parameter count.
   - **Feature Fusion:** The outputs from the small-scale and large-scale branches are fused (via addition or concatenation) to create a rich, multi-scale feature representation.

3. **Tokenization & Transformer:**
   - The fused features pass through a **Tokenization Module** to transform them into sequence tokens.
   - These tokens are processed by a **Transformer Encoder** which learns deep, high-level semantic relationships across the spectral-spatial dimensions.

4. **Classification:**
   - A final **Classification Head** processes the learned tokens to assign pixel-wise class labels.

## 📁 Repository Structure

The code is organized by dataset. Inside the `cls_SSFTT_IP` folder, you will find specific implementations and training notebooks for:
- `Indian_pines/`: Scripts and notebooks for the Indian Pines dataset.
- `Pavia/`: Scripts and notebooks for the Pavia University dataset.
- `Houston/`: Scripts and notebooks for the Houston dataset.

Each dataset folder typically contains:
- `*train*.ipynb`: Jupyter Notebook for training the model and evaluating accuracy.
- `SSFTTnet.py`: The PyTorch model definition containing the novel Dual-Scale Feature Module and Transformer.
- `get_cls_map.py`: Utility script for generating the final classification map image.

## 🚀 How to Run

1. **Prerequisites:**
   Ensure you have Python 3.7+ and the following libraries installed:
   ```bash
   pip install torch torchvision numpy scipy matplotlib scikit-learn jupyter
   ```

2. **Running the Training:**
   - Navigate to the specific dataset folder you want to train on (e.g., `cd cls_SSFTT_IP/Indian_pines`).
   - Launch Jupyter Notebook: `jupyter notebook`.
   - Open and run all cells in the `IP_train_Indian_pines.ipynb` notebook. The notebook handles data loading, model instantiation, training, and final accuracy metrics evaluation.

3. **Generating Classification Maps:**
   - Once trained, the `get_cls_map.py` script (or the corresponding cells in the notebook) will output the predicted pixel-wise classification maps in the `classification_maps` or `cls_result` directories.

## 🙏 Acknowledgements

This project builds upon the open-source repository for the standard SSFTT method:
> L. Sun, G. Zhao, Y. Zheng and Z. Wu, "Spectral–Spatial Feature Tokenization Transformer for Hyperspectral Image Classification," in IEEE Transactions on Geoscience and Remote Sensing, 2022.

We extend our gratitude to the original authors. This repository significantly modifies their baseline by introducing the **Dual-Scale Feature Module (Dilated Conv3D + Conv3D branches)** to achieve superior representation capabilities.
