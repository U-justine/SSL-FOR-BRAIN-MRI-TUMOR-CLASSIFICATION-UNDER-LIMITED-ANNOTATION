"""All settings of the project. Values follow Tables 2.2 and 2.3 of the report."""

DATA_URL = "https://github.com/sartajbhuvaji/brain-tumor-classification-dataset.git"
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
METHODS = ["From Scratch", "ImageNet", "SimCLR v1", "SimCLR v2", "ImageNet + SimCLR"]
COLORS = dict(zip(METHODS, ["#c0392b", "#e08e0b", "#2471a3", "#1e8449", "#7d3c98"]))

CFG = dict(
    image_size=224,
    fractions=[1.0, 0.9, 0.8, 0.5, 0.1, 0.05, 0.01],
    val_split=0.1,
    # SimCLR pretraining (Table 2.2)
    ssl_batch=64, ssl_lr=1e-3, ssl_wd=1e-4, temperature=0.5,
    ssl_epochs={"SimCLR v1": 50, "SimCLR v2": 100, "ImageNet + SimCLR": 100},
    # This method starts from ImageNet weights, so it uses the smaller learning
    # rate that fine-tuning also uses, to avoid destroying what they contain.
    # Fixed before its first run and not changed afterwards. This method was added
    # after the results of the first four methods were known.
    ssl_lr_from_imagenet=1e-4,
    # Fine-tuning (Table 2.3)
    ft_batch=16, ft_lr=1e-4, ft_wd=1e-4, ft_epochs=50, patience=5,
    plateau_patience=5, plateau_factor=0.1,
    # With 1% of labels a normal epoch is only 2 updates, so early stopping
    # would end training before the model learns. Small subsets are therefore
    # repeated until one "epoch" has at least this many updates.
    min_steps=50,
)
