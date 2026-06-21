# ConvCfC vs ConvLSTM for Wildfire Active-Fire Segmentation

This repository contains the code for a master course project in Computer Vision, with focus on next-day
wildfire active-fire segmentation. The project compares a ConvLSTM baseline with
a convolutional CfC-style recurrent model, called ConvCfC, on the
WildfireSpreadTS dataset.

## What Is Included

```text
configs/      Model, data, and trainer config files
figures/      Example figures
models/       ConvLSTM, ConvCfC, CNN-CfC baseline, loss, and Lightning modules
src/          Training and qualitative figure scripts
```

The following folders are expected locally, but are not committed:

```text
WildfireSpreadTS/    Original upstream repository
dataset/             Raw WildfireSpreadTS dataset
dataset_hdf5/        HDF5 version of the dataset
outputs/             Training outputs, checkpoints, and generated figures
wandb/               Local W&B logs
```

## Setup

Clone this project first, then clone the original WildfireSpreadTS repository
inside the project root. This repo uses the WildfireSpreadTS preprocessing and
dataloader code, but does not modify it.

### Windows PowerShell

```powershell
git clone https://github.com/09august/convcfc-vs-convlstm-wildfire.git
cd convcfc-vs-convlstm-wildfire
git clone https://github.com/SebastianGer/WildfireSpreadTS.git
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux

```bash
git clone https://github.com/09august/convcfc-vs-convlstm-wildfire.git
cd convcfc-vs-convlstm-wildfire
git clone https://github.com/SebastianGer/WildfireSpreadTS.git
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.12 was used for the experiments. If the pinned PyTorch version does not
match your CUDA setup, install a suitable PyTorch build for your machine.

## Dataset

Download WildfireSpreadTS from Zenodo:

https://doi.org/10.5281/zenodo.8006177

Place the raw dataset in:

```text
dataset/
```

Create the HDF5 version used by the training scripts:

```powershell
.venv\Scripts\python.exe WildfireSpreadTS\src\preprocess\CreateHDF5Dataset.py `
  --data_dir dataset `
  --target_dir dataset_hdf5
```

The training scripts expect `dataset_hdf5/` to exist in the project root.

## Training

Training uses PyTorch Lightning and offline Weights & Biases logging. Outputs are
saved under `outputs/`, which is ignored by Git.

### ConvLSTM

```powershell
$env:WANDB_MODE="offline"
.venv\Scripts\python.exe src\training.py `
  -c configs\models\convlstm.yaml `
  --trainer configs\trainer_single_gpu_val_f1.yaml `
  --data configs\data_hdf5.yaml `
  --seed_everything 0 `
  --model.init_args.hidden_dim 64 `
  --trainer.max_steps 15000 `
  --trainer.default_root_dir outputs\convlstm_h64_seed0
```

### ConvCfC

```powershell
$env:WANDB_MODE="offline"
.venv\Scripts\python.exe src\training.py `
  -c configs\models\convcfc.yaml `
  --trainer configs\trainer_single_gpu_val_f1.yaml `
  --data configs\data_hdf5.yaml `
  --seed_everything 0 `
  --model.init_args.hidden_dim 64 `
  --trainer.max_steps 15000 `
  --trainer.default_root_dir outputs\convcfc_h64_seed0
```

### CNN-CfC Baseline

```powershell
$env:WANDB_MODE="offline"
.venv\Scripts\python.exe src\training.py `
  -c configs\models\cfc.yaml `
  --trainer configs\trainer_single_gpu_val_f1.yaml `
  --data configs\data_hdf5.yaml `
  --seed_everything 0 `
  --trainer.max_steps 15000 `
  --trainer.default_root_dir outputs\cfc_seed0
```

For additional runs, change `--seed_everything` and
`--trainer.default_root_dir`.

## Testing

Use the same model config as the checkpoint you want to test. Example for
ConvCfC:

```powershell
$env:WANDB_MODE="offline"
.venv\Scripts\python.exe src\training.py `
  -c configs\models\convcfc.yaml `
  --trainer configs\trainer_single_gpu_val_f1.yaml `
  --data configs\data_hdf5.yaml `
  --data.num_workers 0 `
  --model.init_args.hidden_dim 64 `
  --do_train false `
  --do_test true `
  --ckpt_path outputs\convcfc_h64_seed0\wildfire_progression\<run_id>\checkpoints\<checkpoint>.ckpt `
  --trainer.default_root_dir outputs\convcfc_h64_seed0_test
```

Replace `<run_id>` and `<checkpoint>` with the actual checkpoint path from your
local `outputs/` folder.

## Figures

Example figures are kept in `figures/`.

![Selected qualitative prediction scenarios](figures/convlstm_convcfc_scenarios_compact.png)

Qualitative prediction figures can be regenerated with:

```powershell
.venv\Scripts\python.exe src\generate_qualitative_scenario_figure.py
```

Generated figures are written to:

```text
outputs/qualitative_predictions_scenarios/
```

## Notes

- The experiments use fold 0 of WildfireSpreadTS, not the full 12-fold protocol.
- `outputs/`, checkpoints, datasets, W&B logs, and the upstream
  `WildfireSpreadTS/` checkout are intentionally ignored by Git.

## Third-Party Credit

This project builds on the public
[WildfireSpreadTS](https://github.com/SebastianGer/WildfireSpreadTS) repository
and dataset. The dataset is downloaded separately from Zenodo:
https://doi.org/10.5281/zenodo.8006177.

Some dataloader/preprocessing code and the ConvLSTM implementation are adapted
from WildfireSpreadTS. The small CNN-CfC baseline also uses the `ncps` package.
This repository only contains the code needed for my course project; the original
dataset and upstream repository should be cited separately when used.
