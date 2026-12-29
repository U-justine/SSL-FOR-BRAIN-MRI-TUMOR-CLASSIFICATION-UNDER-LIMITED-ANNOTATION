# Self-Supervised Learning for Brain MRI Tumor Classification Under Limited Annotation

First completed as a B.Tech project in Information and Communication Technology at Marwadi University, India.
This version was revised in December 2026 with new code, a cleaned dataset and new experiments.

- **Author:** Umutoni Justine · [Portfolio](https://u-justine.github.io/My-portifolio/) · [GitHub](https://github.com/U-justine)
- **Guide of the original project:** Dr. Nabhan Yousef

The full project report is in [`report/`](report/Brain_MRI_Tumor_Portfolio_Report.pdf).

## Question

Labeling MRI scans needs expert radiologists. Can a model that first learns from
unlabeled scans (SimCLR) classify brain tumors better when only a few labels exist?

Five ResNet-18 models are compared with 100%, 90%, 80%, 50%, 10%, 5% and 1% of the labels:

| Method | Starting weights |
|---|---|
| From Scratch | random |
| ImageNet | trained on natural images |
| SimCLR v1 | 50 epochs of contrastive pretraining, 2-layer projection head |
| SimCLR v2 | 100 epochs of contrastive pretraining, 3-layer projection head |
| ImageNet + SimCLR | ImageNet weights, then 100 epochs of contrastive pretraining on MRI scans, 3-layer projection head |

"SimCLR v2" here means the deeper projection head and longer pretraining. The larger
networks and the distillation step of the original SimCLRv2 paper are not included.

## Results

Test accuracy (%), mean ± standard deviation of three random seeds:

| Label % | Labeled images | From Scratch | ImageNet | SimCLR v1 | SimCLR v2 | ImageNet + SimCLR |
|---|---|---|---|---|---|---|
| 100% | 2300 | 52.5 ± 1.7 | 65.7 ± 9.0 | 53.0 ± 2.7 | 53.2 ± 2.2 | 70.1 ± 1.7 |
| 90% | 2070 | 43.5 ± 9.4 | 67.3 ± 2.6 | 50.6 ± 2.3 | 53.9 ± 1.7 | 68.1 ± 5.2 |
| 80% | 1840 | 48.4 ± 8.4 | 64.6 ± 1.9 | 52.4 ± 2.4 | 52.5 ± 2.2 | 65.1 ± 2.0 |
| 50% | 1150 | 45.3 ± 4.3 | 63.1 ± 0.7 | 49.4 ± 3.7 | 53.9 ± 1.0 | 66.6 ± 1.4 |
| 10% | 230 | 41.0 ± 4.0 | 47.6 ± 0.9 | 45.6 ± 2.4 | 48.7 ± 2.3 | 59.1 ± 0.8 |
| 5% | 115 | 34.8 ± 3.6 | 45.9 ± 8.2 | 41.2 ± 8.9 | 44.9 ± 6.6 | 53.3 ± 2.2 |
| 1% | 22 | 26.9 ± 3.0 | 34.3 ± 2.3 | 29.3 ± 2.1 | 33.7 ± 1.5 | 33.0 ± 2.1 |

![Test accuracy](published_results/figures/accuracy.png)

- ImageNet + SimCLR has the highest mean at every label level except 1%.
- The clear gain is with 10% of the labels: 59.1% against 47.6% for ImageNet (better in all three
  seeds, paired t-test p = 0.002). At the other levels the difference to ImageNet is not
  statistically significant with three seeds.
- SimCLR from random weights is better than training from scratch, but not better than ImageNet
  when 50% or more of the labels are used.
- No method is accurate enough for clinical use. With all labels, the best method finds only 48% of gliomas.

ImageNet + SimCLR was added after the results of the first four methods were known. Its settings
were fixed before its first run and not changed afterwards.

All tables, logs, figures and predictions are in [`published_results/`](published_results).

## Dataset

[Brain Tumor Classification (MRI)](https://www.kaggle.com/dsv/1183165) by Bhuvaji et al., 2020.
It is not included here. [`main.py`](main.py) downloads it if the `dataset` folder is missing.

| Class | Training | Testing |
|---|---|---|
| Glioma | 826 | 100 |
| Meningioma | 822 | 115 |
| No tumor | 395 | 105 |
| Pituitary | 827 | 74 |
| **Total** | **2,870** | **394** |

### Repeated images

The original folders contain exact copies. **251 of the 394 test images are also in the
training folder** (18 glioma, 106 meningioma, 105 no tumor, 22 pituitary). Training on them
would make the test accuracy too high, so the code removes:

- 244 training images that are also in the test folder
- 70 extra copies inside the training folder

This leaves 2,300 training and 256 validation images. The test set is unchanged.
Accuracies are therefore not comparable with work that used the folders as they are.

## Method

| Setting | SimCLR pretraining | Fine-tuning |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.001 (0.0001 when starting from ImageNet), cosine annealing | 0.0001, reduced ×0.1 on plateau |
| Weight decay | 0.0001 | 0.0001 |
| Batch size | 64 | 16 |
| Epochs | 50 (v1), 100 (v2 and ImageNet + SimCLR) | at most 50, early stopping after 5 |
| Loss | NT-Xent, temperature 0.5 | cross-entropy |

- Images are resized to 224 × 224.
- The best epoch is chosen on the validation set. The test set is used only once, at the end.
- Everything is repeated with three random seeds; tables show mean ± standard deviation.
- Small label sets are repeated so that one epoch has at least 50 updates.

## How to run

The published results were made on Kaggle with an NVIDIA Tesla T4 and PyTorch 2.11.0. All 105 models
took about three hours. An NVIDIA GPU is needed for the full run.
On Windows, install the GPU version of PyTorch first:

```
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**Windows:** double-click [`start_windows.bat`](start_windows.bat). It installs everything in a separate `.venv`
folder and runs all steps.

**No NVIDIA GPU:** open [`run_on_kaggle.ipynb`](run_on_kaggle.ipynb) in Kaggle or [`run_on_colab.ipynb`](run_on_colab.ipynb) in Google Colab.

**By hand:**

```
python test_code.py    # check the code
python check_pc.py     # check the PC and estimate the time
python main.py         # run everything
```

One step at a time:

```
python pretrain.py      # 1. SimCLR pretraining
python finetune.py      # 2. train and test the classifiers
python linear_eval.py   # 3. linear evaluation
python make_report.py   # 4. tables and figures
```

If a step stops, run it again: finished parts are skipped.
New results are written to `results/`. Options: `--seeds 1`, `--methods "ImageNet" "SimCLR v2"`, `--data FOLDER`, `--out FOLDER`.

## Files

| File | Purpose |
|---|---|
| [`config.py`](config.py) | all settings |
| [`data_loader.py`](data_loader.py) | load images, remove copies, split the data |
| [`augmentations.py`](augmentations.py) | random crop, flip, rotation, intensity, blur |
| [`networks.py`](networks.py) | ResNet-18, projection heads, NT-Xent loss |
| [`pretrain.py`](pretrain.py) | SimCLR pretraining |
| [`finetune.py`](finetune.py) | training and testing of the five methods |
| [`linear_eval.py`](linear_eval.py) | linear evaluation of frozen encoders |
| [`make_report.py`](make_report.py) | tables and figures |
| [`main.py`](main.py) | runs all steps |
| [`check_pc.py`](check_pc.py), [`test_code.py`](test_code.py) | checks |
| [`utils.py`](utils.py) | shared helpers |
| [`start_windows.bat`](start_windows.bat) | set up and run on Windows |
| [`run_on_colab.ipynb`](run_on_colab.ipynb), [`run_on_kaggle.ipynb`](run_on_kaggle.ipynb) | run on Google Colab or Kaggle |
| [`published_results/`](published_results/) | results of the report |
| [`report/`](report/) | the project report (PDF) |

## Limitations

- One public dataset with 2D images. It has no patient numbers, so different slices of
  the same patient may be in both training and test data.
- Only exact copies are removed, not images that are almost the same.
- The validation set has 256 labeled images even when only 1% of training labels are used.
- For research and education only. Not for medical diagnosis.

## References

1. S. Bhuvaji, A. Kadam, P. Bhumkar, S. Dedge, S. Kanchan. *Brain Tumor Classification (MRI)*. Kaggle, 2020. doi:10.34740/KAGGLE/DSV/1183165
2. T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML, 2020.
3. T. Chen, S. Kornblith, K. Swersky, M. Norouzi, G. Hinton. *Big Self-Supervised Models are Strong Semi-Supervised Learners*. NeurIPS, 2020.
4. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR, 2016.
