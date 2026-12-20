"""Checks the pipeline does what the README says, without a GPU or a dataset.

- The training setup (model, optimizer, scheduler) is built from
    config/config.yaml by name at runtime.
- The pretrained ResNet is adapted to small images: it takes a 32x32 CIFAR
    image, keeps more of its resolution through the stem (no max-pool), and
    outputs one score per class.
- job_gen.py turns config/jobs.yaml into the Slurm scripts committed in job/.
"""

import pathlib

import torch
import yaml

import module as m

ROOT = pathlib.Path(__file__).parent.parent
CIFAR100_CLASSES = 100


def test_training_setup_is_built_from_the_yaml_config():
    config = m.load_config(str(ROOT / "config" / "config.yaml"))
    model = m.get_model(
        name=config["model"]["name"], depth=3, num_classes=CIFAR100_CLASSES
    )
    optimizer = m.get_optimizer(
        model, config["optimizer"]["name"], **config["optimizer"]["args"]
    )
    scheduler = m.get_scheduler(
        optimizer, config["scheduler"]["name"], **config["scheduler"]["args"]
    )
    criterion = m.get_module(torch.nn, config["criterion"]["name"])()

    assert type(optimizer).__name__ == "Adam"
    assert optimizer.defaults["lr"] == 0.001
    assert optimizer.defaults["weight_decay"] == 1e-4
    assert type(scheduler).__name__ == "ReduceLROnPlateau"
    assert type(criterion).__name__ == "CrossEntropyLoss"

    # A batch of 32x32 RGB images gives one score per CIFAR-100 class.
    model.eval()
    with torch.no_grad():
        images = torch.randn(2, 3, 32, 32)
        assert model(images).shape == (2, CIFAR100_CLASSES)
        # Without the max-pool, the stem halves 32x32 once (to 16x16) instead
        # of twice (to 8x8), so small images keep more detail.
        stem = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        assert stem.shape[-2:] == (16, 16)


def test_job_scripts_are_generated_from_the_manifest(tmp_path):
    jobs = yaml.safe_load((ROOT / "config" / "jobs.yaml").read_text())
    for job in jobs.values():
        m.create_job(**job, script_dir=str(tmp_path))
        name = job["name"]
        generated = (tmp_path / f"{name}.slurm").read_text()
        assert generated == (ROOT / "job" / f"{name}.slurm").read_text(), name
