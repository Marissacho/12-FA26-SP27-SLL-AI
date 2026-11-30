"""finetune_vtc.py - Step 2 of fine-tuning: continue training VTC 2.0 on our dataset.

Based on finetune-vtc.py from arxaqapi/vtc-finetune (the reference the client gave us).
Changes from the original:
  - --set overrides config values without editing the YAML (e.g. train.max_epochs=20)
  - a fixed random seed, so runs can be repeated
  - CSV training logs and a copy of the exact config in the output folder
  - refuses to write into an output folder that already has checkpoints

Run it inside the vtc-finetune environment so the pinned segma version is used:

    uv run --project ~/vtc-finetune python finetuning/finetune_vtc.py \
        --dataset /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1 \
        --output  /mnt/na1/eecs/srdesign/csar/runs/sll_v1_run1 \
        --set train.max_epochs=20 train.batch_size=32

The dataset folder is the output of finetuning/build_dataset.py.
"""

import argparse
import sys
from pathlib import Path
from types import MethodType

import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from segma.config import load_config
from segma.data import SegmaFileDataset, SegmentationDataLoader
from segma.models import SurgicalHydraHubert
from segma.utils.encoders import MultiLabelEncoder
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


def finetune(args: argparse.Namespace) -> None:
    checkpoints = args.output / "checkpoints"
    if checkpoints.exists() and any(checkpoints.iterdir()):
        sys.exit(f"{checkpoints} already has checkpoints. Use a new --output folder for each run.")
    checkpoints.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(args.seed, workers=True)

    # The VTC 2.0 config, with our dataset path and any --set overrides.
    config = load_config(config_path=args.config_file, cli_extra_args=args.set)
    config.data.dataset_path = str(args.dataset)
    config.save(args.output / "config.yml")  # inference needs the same config as training
    print(f"[log] - lr={config.train.lr} batch_size={config.train.batch_size} "
          f"max_epochs={config.train.max_epochs} classes={config.data.classes}", flush=True)

    label_encoder = MultiLabelEncoder(config.data.classes)

    print("[log] - loading VTC 2.0 checkpoint...", flush=True)
    model = SurgicalHydraHubert.load_from_checkpoint(
        args.checkpoint, label_encoder=label_encoder, config=config, train_from_scratch=False
    )

    # Same optimizer as the reference: AdamW, and lower the learning rate
    # when validation loss stops improving.
    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=config.train.lr)
        return {
            "optimizer": optimizer,
            "lr_scheduler": ReduceLROnPlateau(
                optimizer, mode="min", patience=config.train.scheduler.patience
            ),
            "monitor": "val/loss",
        }

    model.configure_optimizers = MethodType(configure_optimizers, model)

    print("[log] - loading dataset...", flush=True)
    dataset = SegmaFileDataset(
        base_p=args.dataset,
        classes=config.data.classes,
        chunk_duration_s=config.audio.chunk_duration_s,
        sample_rate=config.audio.sample_rate,
    )
    dataset.load(use_cache=False)
    for split in ("train", "val", "test"):
        print(f"[log] - {split}: {len(dataset.subset_to_uris[split])} recordings", flush=True)
    removed = {k: len(v) for k, v in dataset.removed_uris.items() if v}
    if removed:
        print(f"[log] - removed by segma: {removed}", flush=True)

    datamodule = SegmentationDataLoader(
        dataset=dataset,
        label_encoder=label_encoder,
        config=config,
        conv_settings=model.conv_settings,
        audio_preparation_hook=model.audio_preparation_hook,
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=args.devices,
        precision=args.precision,
        max_epochs=config.train.max_epochs,
        logger=CSVLogger(save_dir=args.output, name="logs"),
        callbacks=[
            ModelCheckpoint(
                monitor="val/loss",
                mode="min",
                save_top_k=args.keep_top_k,
                save_last=True,
                dirpath=checkpoints,
                filename="epoch={epoch:02d}-val_loss={val/loss:.3f}",
                auto_insert_metric_name=False,
            ),
            EarlyStopping(monitor="val/loss", mode="min", patience=args.patience, strict=True),
            LearningRateMonitor(),
        ],
    )

    print("[log] - fine-tuning...", flush=True)
    trainer.fit(model, datamodule=datamodule)
    print(f"[log] - done. Best checkpoint: {trainer.checkpoint_callback.best_model_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune VTC 2.0 on our dataset.")
    parser.add_argument("--dataset", type=Path, required=True,
                        help="folder made by finetuning/build_dataset.py")
    parser.add_argument("--output", type=Path, required=True,
                        help="new folder for this run's checkpoints, logs and config")
    parser.add_argument("--config-file", type=Path, default=Path("VTC-2.0/model/config.yml"),
                        help="VTC 2.0 config (relative to the vtc-finetune folder by default)")
    parser.add_argument("--checkpoint", type=Path, default=Path("VTC-2.0/model/best.ckpt"),
                        help="pretrained VTC 2.0 weights to start from")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.lr=1e-5 train.batch_size=32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--devices", type=int, default=1, help="number of GPUs (keep 1 for now)")
    parser.add_argument("--precision", default="32-true",
                        help="'32-true' (same as reference) or 'bf16-mixed' to save GPU memory")
    parser.add_argument("--patience", type=int, default=10,
                        help="stop after this many epochs without a better val/loss")
    parser.add_argument("--keep-top-k", type=int, default=3,
                        help="how many best checkpoints to keep (each is about 1 GB)")
    args = parser.parse_args()

    for path in (args.dataset, args.config_file, args.checkpoint):
        if not path.exists():
            sys.exit(f"Not found: {path}")
    if args.checkpoint.stat().st_size < 1_000_000:
        sys.exit(f"{args.checkpoint} is tiny: it is a git-lfs pointer. Run `git lfs pull` in vtc-finetune/VTC-2.0.")

    finetune(args)


if __name__ == "__main__":
    main()
