# Slurm CNN

A config-driven PyTorch script for training image classifiers on a Slurm
cluster, plus a small generator for the Slurm job scripts. Final project for
USC CARC's ITP 450, December 2024.

## What it does

`main.py` trains one model, end to end:

- **Everything comes from [`config/config.yaml`](config/config.yaml).** The
  dataset, model, loss, optimizer and learning-rate scheduler are looked up
  by name in `torchvision.datasets`, `torchvision.models`, `torch.nn`,
  `torch.optim` and `torch.optim.lr_scheduler` at runtime, so switching from
  `Adam` to `SGD` or from CIFAR-100 to CIFAR-10 is a config edit. A typo gets
  a "did you mean" suggestion.
- **Pretrained ResNets adapted to small images.** The model loads ImageNet
  weights, swaps the first convolution for one that matches the dataset's
  channel count, removes the max-pool so 32×32 images aren't shrunk to 8×8
  in the stem, and replaces the final layer with one output per class.
- **Data.** The dataset is downloaded, its per-channel mean and std are
  measured, and training images get random crops and flips.
- **Tracking.** Loss and accuracy go to TensorBoard each epoch; a checkpoint
  is saved every `save_interval` epochs and the best test accuracy is kept as
  `model_best.pth`.

`job_gen.py` turns [`config/jobs.yaml`](config/jobs.yaml) into Slurm batch
scripts in [`job/`](job): one per entry, with its nodes, GPUs, memory and
time limit, each activating a conda environment and running `main.py` with
its own output folder.

## Limits

- Training runs on a single GPU. The 4-GPU job scripts request more GPUs, but
  the code doesn't use `DataParallel` or `DistributedDataParallel`, so the
  extra GPUs sit idle.
- The job scripts differ only in the hardware they request; they all train
  the same configuration.
- Only ResNet-family models fit the stem and head changes above.

## Running it

```bash
pip install -r requirements.txt
python main.py --dest my_run          # trains with config/config.yaml; output in model/my_run
python job_gen.py                     # writes job/*.slurm from config/jobs.yaml
sbatch job/1gpu_1node.slurm           # on the cluster
tensorboard --logdir model/my_run/logs
```

`archive/main.ipynb` is the notebook the script grew out of.

## Tests

`tests/test_pipeline.py` checks, on a CPU with no dataset, that the training
setup is built from `config/config.yaml`, that the adapted ResNet turns a
32×32 image into 100 class scores with a 16×16 (not 8×8) stem output, and
that `job_gen.py` reproduces the committed job scripts. CI runs it on every
PR. It downloads the pretrained ResNet-50 weights (about 100 MB) the first
time.

```bash
pip install pytest
python -m pytest -q
```
