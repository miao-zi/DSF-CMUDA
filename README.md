# DSF-CMUDA

**DSF-CMUDA: A Dynamic Spatial-Frequency Co-Modulation Unsupervised Domain Adaptation Framework for Cross-Modal Medical Image Segmentation**

## Contributions

1. **Anatomic-FDA**: an anatomy-guided dynamic frequency-domain alignment module that generates modality-adaptive frequency masks from anatomical priors and semantic labels to enhance anatomy-related components and suppress modality-specific noise.
2. **ACG**: an anatomical consistency gating fusion mechanism that dynamically fuses spatial and frequency-branch features under the anatomical attention weights from Anatomic-FDA.
3. **Med-CFMix**: an anatomy-constrained frequency-domain mixing strategy, coupled with conditional frequency-domain adversarial regularization, to bridge source and target modalities without disrupting anatomical structure.

## Requirements

- Python 3.8+
- PyTorch >= 2.1.0, torchvision >= 0.16.0
- MONAI >= 1.3.0, SimpleITK >= 2.3.0, nibabel >= 5.1.0
- numpy >= 1.24.0, scipy >= 1.11.0, tqdm >= 4.66.0, tensorboard >= 2.15.0, pyyaml >= 6.0.1

Install all dependencies with:

```bash
pip install -r requirements.txt
```
