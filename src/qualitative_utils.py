import os
import sys
from pathlib import Path

import torch
import torch.utils.data.dataset as torch_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WILDFIRE_SRC = PROJECT_ROOT / "WildfireSpreadTS" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(WILDFIRE_SRC))

if not hasattr(torch_dataset, "T_co") and hasattr(torch_dataset, "_T_co"):
    torch_dataset.T_co = torch_dataset._T_co

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

from dataloader.FireSpreadDataModule import FireSpreadDataModule  # noqa: E402
from models import ConvCfCLightning, ConvLSTMLightning  # noqa: E402


COMMON_MODEL_ARGS = {
    "n_channels": 40,
    "loss_function": "Jaccard",
    "img_height_width": [128, 128],
    "kernel_size": [3, 3],
    "num_layers": 1,
    "hidden_dim": 64,
}

MODEL_SPECS = {
    "convlstm_h64": (
        ConvLSTMLightning,
        "outputs/convlstm_val_f1/wildfire_progression/10x2pb7e/"
        "checkpoints/epoch=50-step=12597.ckpt",
    ),
    "convcfc_h64": (
        ConvCfCLightning,
        "outputs/convcfc_val_f1_seed0_h64/wildfire_progression/t0oym73y/"
        "checkpoints/epoch=58-step=14573.ckpt",
    ),
}


def load_models(device):
    loaded = {}
    for name, (model_class, relative_checkpoint) in MODEL_SPECS.items():
        checkpoint_path = PROJECT_ROOT / relative_checkpoint
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        model = model_class(**COMMON_MODEL_ARGS)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        loaded[name] = model.eval().to(device)
    return loaded


def make_test_dataset():
    datamodule = FireSpreadDataModule(
        data_dir="dataset_hdf5",
        batch_size=1,
        n_leading_observations=5,
        n_leading_observations_test_adjustment=5,
        crop_side_length=128,
        load_from_hdf5=True,
        num_workers=0,
        remove_duplicate_features=False,
        features_to_keep=None,
        return_doy=False,
        data_fold_id=0,
    )
    datamodule.setup("test")
    return datamodule.test_dataset


def predict(model, inputs, target, device):
    with torch.inference_mode():
        prediction, _ = model.get_pred_and_gt(
            (inputs.unsqueeze(0).to(device), target.unsqueeze(0).to(device))
        )
    return torch.sigmoid(prediction.squeeze(0)).cpu()


def binary_iou(probabilities, target, threshold=0.5):
    prediction = probabilities >= threshold
    target = target.bool()
    intersection = (prediction & target).sum().float()
    union = (prediction | target).sum().float()
    return float((intersection / (union + 1e-8)).item())


def tp_fp_fn_overlay(prediction, target):
    prediction = prediction.bool()
    target = target.bool()
    overlay = torch.zeros((*target.shape, 3), dtype=torch.float32)
    overlay[prediction & target] = torch.tensor([0.2, 1.0, 0.2])
    overlay[prediction & ~target] = torch.tensor([1.0, 0.1, 0.1])
    overlay[~prediction & target] = torch.tensor([0.1, 0.25, 1.0])
    return overlay
