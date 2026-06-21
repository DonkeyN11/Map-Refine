#!/usr/bin/env python3
"""
SMP U-Net Road Segmentation Training Script

Trains a segmentation network (smp.Unet with efficientnet-b0 backbone)
on DeepGlobe or Haikou road datasets. Supports domain adaptation via
pretrained weights and encoder freezing.

Usage:
    python train_smp_road.py --dataset deepglobe --epochs 50 --batch_size 8
    python train_smp_road.py --dataset haikou --pretrained prototype/checkpoints/smp_unet_eb0_deepglobe_best.pth
"""

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_smp_road")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_iou(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute per-batch IoU between binary predictions and targets.

    Args:
        pred: (B, 1, H, W) logits or probabilities.
        target: (B, 1, H, W) binary {0, 1}.

    Returns:
        Scalar IoU tensor.
    """
    pred = (pred > 0).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return (intersection / (union + eps)).mean()


def compute_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute per-batch Dice coefficient.

    Args:
        pred: (B, 1, H, W) logits or probabilities.
        target: (B, 1, H, W) binary {0, 1}.

    Returns:
        Scalar Dice tensor.
    """
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    cardinality = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2.0 * intersection / (cardinality + eps)).mean()


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class DiceBCELoss(nn.Module):
    """Combined Dice + Binary Cross-Entropy loss (1:1 weighting)."""

    def __init__(self, weight_dice: float = 1.0, weight_bce: float = 1.0, smooth: float = 1e-7):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined loss.

        Args:
            pred: (B, 1, H, W) logits.
            target: (B, 1, H, W) binary {0, 1}.

        Returns:
            Scalar loss tensor.
        """
        # BCE component
        bce_loss = self.bce(pred, target)

        # Dice component (soft Dice on sigmoid probabilities)
        prob = torch.sigmoid(pred)
        prob = prob.contiguous().view(prob.size(0), -1)
        target_f = target.contiguous().view(target.size(0), -1)

        intersection = (prob * target_f).sum(dim=1)
        cardinality = prob.sum(dim=1) + target_f.sum(dim=1)
        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = dice_loss.mean()

        return self.weight_bce * bce_loss + self.weight_dice * dice_loss


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------
class TrainAugmentation:
    """Training-time augmentations applied after resize."""

    def __init__(self, size: Tuple[int, int] = (512, 512)):
        self.resize = transforms.Resize(size, antialias=True)
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.vflip = transforms.RandomVerticalFlip(p=0.5)
        self.rotation = transforms.RandomRotation(degrees=15, fill=0, interpolation=transforms.InterpolationMode.BILINEAR)
        self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)

    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply augmentations to image and mask pair.

        Args:
            image: (3, H, W) float tensor, [0, 1] range or ImageNet-normalized.
            mask: (1, H, W) float tensor, {0, 1}.

        Returns:
            Augmented (image, mask) tuple.
        """
        # Resize
        image = self.resize(image)
        mask = self.resize(mask.unsqueeze(0)).squeeze(0)  # (1, H, W)
        mask = (mask > 0.5).float()

        # Random horizontal flip
        seed = torch.randint(0, 2, (1,)).item()
        if seed == 1:
            image = self.hflip(image)
            mask = self.hflip(mask)

        # Random vertical flip
        seed = torch.randint(0, 2, (1,)).item()
        if seed == 1:
            image = self.vflip(image)
            mask = self.vflip(mask)

        # Random rotation (with mask interpolation as NEAREST via threshold)
        angle = (torch.rand(1).item() - 0.5) * 30.0  # [-15, 15]
        image = transforms.functional.rotate(image, angle, fill=0.0,
                                             interpolation=transforms.InterpolationMode.BILINEAR)
        mask = transforms.functional.rotate(mask, angle, fill=0,
                                            interpolation=transforms.InterpolationMode.NEAREST)
        mask = (mask > 0.5).float()

        # Color jitter on image only
        image = self.color_jitter(image)

        return image, mask


class ValTransform:
    """Validation-time transform: resize + normalize (no augmentation)."""

    def __init__(self, size: Tuple[int, int] = (512, 512)):
        self.resize = transforms.Resize(size, antialias=True)

    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resize image and mask to target size.

        Args:
            image: (3, H, W) float tensor.
            mask: (1, H, W) float tensor, {0, 1}.

        Returns:
            (image, mask) tuple resized to target size.
        """
        image = self.resize(image)
        mask = self.resize(mask.unsqueeze(0)).squeeze(0)
        mask = (mask > 0.5).float()
        return image, mask


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


# ---------------------------------------------------------------------------
# Dataset – DeepGlobe
# ---------------------------------------------------------------------------
class DeepGlobeDataset(Dataset):
    """DeepGlobe Road Extraction Dataset.

    Expects:
        data/deepglobe_roads/train/        – RGB images (*.jpg, *.png)
        data/deepglobe_roads/train_mask/    – binary masks (*.png)
    Images and masks are matched by filename stem.
    A split fraction is held out for validation.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        val_frac: float = 0.15,
        size: Tuple[int, int] = (512, 512),
        augment: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.img_dir = self.root_dir / "train"
        self.mask_dir = self.root_dir / "train_mask"
        self.augment = augment
        self.size = size

        assert self.img_dir.exists(), f"Image directory not found: {self.img_dir}"
        assert self.mask_dir.exists(), f"Mask directory not found: {self.mask_dir}"

        # Gather image paths
        image_paths = sorted(self.img_dir.glob("*"))
        if len(image_paths) == 0:
            # Try common extensions
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
                image_paths = sorted(self.img_dir.glob(ext))
                if len(image_paths) > 0:
                    break

        assert len(image_paths) > 0, f"No images found in {self.img_dir}"

        # Match masks by stem
        self.pairs: List[Tuple[Path, Path]] = []
        for img_path in image_paths:
            stem = img_path.stem
            # Try exact match first, then common mask suffixes
            mask_candidates = [
                self.mask_dir / f"{stem}.png",
                self.mask_dir / f"{stem}_mask.png",
                self.mask_dir / f"{stem}_m.png",
                self.mask_dir / f"{img_path.name}",  # same filename
            ]
            for mc in mask_candidates:
                if mc.exists():
                    self.pairs.append((img_path, mc))
                    break

        assert len(self.pairs) > 0, f"No matching mask pairs found in {self.mask_dir}"

        # Shuffle and split
        random.shuffle(self.pairs)
        n_val = max(1, int(len(self.pairs) * val_frac))
        if split == "train":
            self.pairs = self.pairs[:-n_val]
        else:
            self.pairs = self.pairs[-n_val:]

        logger.info(
            "DeepGlobeDataset(%s): %d samples (size=%s, augment=%s)",
            split, len(self.pairs), self.size, self.augment,
        )

        self.transform = TrainAugmentation(self.size) if self.augment else ValTransform(self.size)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        # Load image
        image = cv2.imread(str(img_path))
        assert image is not None, f"Failed to load image: {img_path}"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0

        # Load mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"Failed to load mask: {mask_path}"
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        # Normalize: handle both 0/255 and 0/1 masks
        if mask.max() > 1.0:
            mask = mask / 255.0
        mask = (mask > 0.5).float()

        # Augment / resize
        image, mask = self.transform(image, mask)

        # Normalize image
        image = normalize(image)

        return image, mask


# ---------------------------------------------------------------------------
# Dataset – Haikou (from CaMM-processed trajectories)
# ---------------------------------------------------------------------------
class HaikouDataset(Dataset):
    """Haikou road dataset built from CaMM-processed trajectories.

    Reads a manifest JSON with the following structure:
    [
        {
            "image": "path/to/satellite_chip.png",
            "mask": "path/to/road_mask.png",
            "weight": 1.0  (optional, for sample weighting)
        },
        ...
    ]

    If no train/val keys exist in the manifest, a random val_frac split
    is performed.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        val_frac: float = 0.15,
        size: Tuple[int, int] = (512, 512),
        augment: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.augment = augment
        self.size = size

        assert self.manifest_path.exists(), f"Manifest not found: {self.manifest_path}"

        with open(self.manifest_path, "r") as f:
            manifest = json.load(f)

        # Support both top-level split keys and flat list
        if isinstance(manifest, dict):
            if split in manifest:
                entries = manifest[split]
            elif "train" in manifest or "val" in manifest or "test" in manifest:
                # Attempt to read the requested split, fall back to all
                available = list(manifest.keys())
                logger.warning(
                    "Split '%s' not found in manifest keys %s; using all entries",
                    split, available,
                )
                entries = []
                for v in manifest.values():
                    if isinstance(v, list):
                        entries.extend(v)
            else:
                entries = []
                for v in manifest.values():
                    if isinstance(v, list):
                        entries.extend(v)
                # Split randomly
                random.shuffle(entries)
                n_val = max(1, int(len(entries) * val_frac))
                entries = entries[-n_val:] if split == "val" else entries[:-n_val]
        elif isinstance(manifest, list):
            entries = list(manifest)
            random.shuffle(entries)
            n_val = max(1, int(len(entries) * val_frac))
            entries = entries[-n_val:] if split == "val" else entries[:-n_val]
        else:
            raise ValueError(f"Unexpected manifest format at {manifest_path}")

        # Resolve image and mask paths
        manifest_dir = self.manifest_path.parent
        self.samples: List[Tuple[str, str, float]] = []
        for entry in entries:
            img = entry.get("sat_path") or entry.get("image", "")
            msk = entry.get("mask_path") or entry.get("mask", "")
            weight = entry.get("weight", 1.0)
            # Resolve relative to manifest directory if not absolute
            if not os.path.isabs(img):
                img = str(manifest_dir / img)
            if not os.path.isabs(msk):
                msk = str(manifest_dir / msk)
            if os.path.exists(img) and os.path.exists(msk):
                self.samples.append((img, msk, weight))
            else:
                logger.warning("Skipping missing pair: img=%s, mask=%s", img, msk)

        assert len(self.samples) > 0, (
            f"No valid image-mask pairs found in manifest (split={split})"
        )

        logger.info(
            "HaikouDataset(%s): %d samples (size=%s, augment=%s)",
            split, len(self.samples), self.size, self.augment,
        )

        self.transform = TrainAugmentation(self.size) if self.augment else ValTransform(self.size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path, _ = self.samples[idx]

        # Load image
        image = cv2.imread(str(img_path))
        assert image is not None, f"Failed to load image: {img_path}"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0

        # Load mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"Failed to load mask: {mask_path}"
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        # Normalize: handle both 0/255 and 0/1 masks
        if mask.max() > 1.0:
            mask = mask / 255.0
        mask = (mask > 0.5).float()

        # Augment / resize
        image, mask = self.transform(image, mask)

        # Normalize image
        image = normalize(image)

        return image, mask


# ---------------------------------------------------------------------------
# Collate function (standard – no special handling needed)
# ---------------------------------------------------------------------------
def default_collate(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    images = torch.stack([b[0] for b in batch], dim=0)
    masks = torch.stack([b[1] for b in batch], dim=0)
    return images, masks


# ---------------------------------------------------------------------------
# Create model
# ---------------------------------------------------------------------------
def create_model(pretrained_path: Optional[str] = None, freeze_encoder: bool = False) -> nn.Module:
    """Build SMP U-Net with efficientnet-b0 backbone.

    Args:
        pretrained_path: Optional path to a .pth checkpoint to load.
            If None, uses ImageNet-pretrained encoder from SMP.
        freeze_encoder: If True, freezes all encoder parameters.

    Returns:
        PyTorch model on appropriate device (CPU if no CUDA).
    """
    # Try loading with ImageNet weights; fall back to cached/timm weights
    # if HuggingFace Hub is unreachable (no-internet scenario).
    CACHE_PATH = os.path.expanduser(
        "~/.cache/torch/hub/checkpoints/efficientnet-b0-355c32eb.pth"
    )

    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )

    # Load cached timm ImageNet weights if available
    if os.path.exists(CACHE_PATH):
        logger.info("Loading cached encoder weights from %s", CACHE_PATH)
        cache_state = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        # SMP encoder's load_state_dict pops classifier keys but doesn't
        # return the result, so we use the parent class method directly.
        from segmentation_models_pytorch.encoders._efficientnet import EfficientNet
        result = EfficientNet.load_state_dict(model.encoder, cache_state, strict=False)
        if result is not None and result.missing_keys:
            logger.warning("Encoder missing keys from cache: %d", len(result.missing_keys))
        if result is not None and result.unexpected_keys:
            logger.warning("Encoder unexpected keys from cache: %d", len(result.unexpected_keys))
    else:
        logger.warning(
            "No cached ImageNet weights found; encoder will be randomly initialised."
        )

    if pretrained_path is not None:
        logger.info("Loading full model weights from %s", pretrained_path)
        state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        # Handle both direct state_dict and wrapped checkpoint format
        state_dict = state.get("model_state_dict", state)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning("Missing keys in checkpoint: %d", len(missing))
        if unexpected:
            logger.warning("Unexpected keys in checkpoint: %d", len(unexpected))

    if freeze_encoder:
        logger.info("Freezing encoder parameters")
        for name, param in model.encoder.named_parameters():
            param.requires_grad = False

    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    log_interval: int = 20,
) -> float:
    """Run one training epoch.

    Args:
        model: The segmentation model.
        loader: Training data loader.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Torch device.
        epoch: Current epoch number (0-based).
        writer: TensorBoard writer.
        log_interval: Log every N batches.

    Returns:
        Average loss for this epoch.
    """
    model.train()
    total_loss = 0.0
    total_batches = len(loader)
    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [train]", leave=False)

    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Update progress bar
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # TensorBoard logging
        global_step = epoch * total_batches + batch_idx
        if batch_idx % log_interval == 0:
            writer.add_scalar("train/batch_loss", loss.item(), global_step)

    avg_loss = total_loss / total_batches
    writer.add_scalar("train/epoch_loss", avg_loss, epoch)
    return avg_loss


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    dataset_name: str = "val",
) -> Dict[str, float]:
    """Run validation and compute metrics.

    Args:
        model: The segmentation model.
        loader: Validation data loader.
        criterion: Loss function.
        device: Torch device.
        epoch: Current epoch number.
        writer: TensorBoard writer.
        dataset_name: Name for logging/TensorBoard.

    Returns:
        Dictionary with keys 'loss', 'iou', 'dice'.
    """
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_batches = len(loader)

    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [{dataset_name}]", leave=False)

    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item()
        total_iou += compute_iou(logits, masks).item()
        total_dice += compute_dice(logits, masks).item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "iou": f"{total_iou / max(1, pbar.n):.4f}",
        })

    avg_loss = total_loss / total_batches
    avg_iou = total_iou / total_batches
    avg_dice = total_dice / total_batches

    writer.add_scalar(f"{dataset_name}/loss", avg_loss, epoch)
    writer.add_scalar(f"{dataset_name}/iou", avg_iou, epoch)
    writer.add_scalar(f"{dataset_name}/dice", avg_dice, epoch)

    logger.info(
        "%s — Epoch %d — Loss: %.4f  IoU: %.4f  Dice: %.4f",
        dataset_name.capitalize(), epoch + 1, avg_loss, avg_iou, avg_dice,
    )

    return {"loss": avg_loss, "iou": avg_iou, "dice": avg_dice}


# ---------------------------------------------------------------------------
# Save checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(
    model: nn.Module,
    path: str,
    extra: Optional[Dict] = None,
) -> None:
    """Save model state dict and optional metadata.

    Args:
        model: Model to save.
        path: Output file path.
        extra: Optional dictionary of metadata to include.
    """
    save_dir = os.path.dirname(path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    state = {"model_state_dict": model.state_dict()}
    if extra is not None:
        state.update(extra)

    torch.save(state, path)
    logger.info("Checkpoint saved to %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SMP U-Net for road segmentation",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="deepglobe",
        choices=["deepglobe", "haikou"],
        help="Dataset to train on (default: deepglobe).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size per GPU (default: 8).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Peak learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Path to pretrained .pth checkpoint for domain adaptation.",
    )
    parser.add_argument(
        "--freeze_encoder_epochs",
        type=int,
        default=0,
        help="Freeze encoder for the first N epochs (default: 0 = no freezing).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="prototype/checkpoints",
        help="Directory for checkpoints and logs (default: prototype/checkpoints).",
    )
    parser.add_argument(
        "--val_frac",
        type=float,
        default=0.15,
        help="Fraction of data held out for validation (default: 0.15).",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=20,
        help="Log training metrics every N batches (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader num_workers (default: 4).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint path (loads optimizer + epoch state).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info("CUDA memory: %.1f GB", torch.cuda.get_device_properties(0).total_memory / 1e9)

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    # Model
    freeze_encoder = args.freeze_encoder_epochs > 0
    model = create_model(
        pretrained_path=args.pretrained,
        freeze_encoder=False,  # handled per-epoch below
    )
    model = model.to(device)
    logger.info(
        "Model: SMP U-Net (efficientnet-b0), params: %.2fM",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    # Loss, optimizer, scheduler
    criterion = DiceBCELoss(weight_dice=1.0, weight_bce=1.0)

    # Separate parameter groups for encoder vs decoder if encoder is frozen
    if freeze_encoder:
        # Will freeze at epoch start; for now just create optimizer with all params
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
    )

    # Data
    data_root = Path(os.environ.get("DATA_DIR", "data"))
    deepglobe_root = data_root / "deepglobe_roads"
    haikou_manifest = data_root / "deepglobe_roads" / "haikou_manifest.json"

    if args.dataset == "deepglobe":
        train_dataset = DeepGlobeDataset(
            root_dir=str(deepglobe_root),
            split="train",
            val_frac=args.val_frac,
            size=(512, 512),
            augment=True,
        )
        val_dataset = DeepGlobeDataset(
            root_dir=str(deepglobe_root),
            split="val",
            val_frac=args.val_frac,
            size=(512, 512),
            augment=False,
        )
    else:  # haikou
        train_dataset = HaikouDataset(
            manifest_path=str(haikou_manifest),
            split="train",
            val_frac=args.val_frac,
            size=(512, 512),
            augment=True,
        )
        val_dataset = HaikouDataset(
            manifest_path=str(haikou_manifest),
            split="val",
            val_frac=args.val_frac,
            size=(512, 512),
            augment=False,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=default_collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=default_collate,
        drop_last=False,
    )

    logger.info(
        "Training samples: %d  |  Validation samples: %d",
        len(train_dataset), len(val_dataset),
    )

    # Resume from checkpoint
    start_epoch = 0
    best_iou = 0.0
    if args.resume is not None:
        logger.info("Resuming from checkpoint: %s", args.resume)
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_iou = checkpoint.get("best_iou", 0.0)
        logger.info("Resumed at epoch %d with best IoU %.4f", start_epoch, best_iou)

    # Training log
    training_log: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": [], "lr": []}

    # Paths
    best_path = output_dir / f"smp_unet_eb0_{args.dataset}_best.pth"
    final_path = output_dir / f"smp_unet_eb0_{args.dataset}_final.pth"

    # Training loop
    logger.info("=" * 60)
    logger.info("Starting training for %d epochs", args.epochs)
    logger.info("=" * 60)

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Freeze encoder for first N epochs
        if args.freeze_encoder_epochs > 0 and epoch == start_epoch:
            # If we just resumed, don't re-freeze if already past the threshold
            if epoch < args.freeze_encoder_epochs:
                logger.info("Freezing encoder (epoch %d < %d)", epoch, args.freeze_encoder_epochs)
                for param in model.encoder.parameters():
                    param.requires_grad = False
            else:
                logger.info("Unfreezing encoder (epoch %d >= %d)", epoch, args.freeze_encoder_epochs)
                for param in model.encoder.parameters():
                    param.requires_grad = True

        # Unfreeze encoder when freeze_encoder_epochs is reached
        if args.freeze_encoder_epochs > 0 and epoch == args.freeze_encoder_epochs:
            logger.info("Unfreezing encoder at epoch %d", epoch)
            for param in model.encoder.parameters():
                param.requires_grad = True

        # Train
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            writer=writer,
            log_interval=args.log_interval,
        )

        # Validate
        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            writer=writer,
            dataset_name="val",
        )

        # Scheduler step (after validation)
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/lr", current_lr, epoch)

        # Log
        epoch_time = time.time() - epoch_start
        logger.info(
            "Epoch %3d/%d — Time: %5.1fs — LR: %.2e — Train Loss: %.4f — Val Loss: %.4f — Val IoU: %.4f — Val Dice: %.4f",
            epoch + 1, args.epochs, epoch_time, current_lr,
            train_loss, val_metrics["loss"], val_metrics["iou"], val_metrics["dice"],
        )

        # Save training log
        training_log["train_loss"].append(train_loss)
        training_log["val_loss"].append(val_metrics["loss"])
        training_log["val_iou"].append(val_metrics["iou"])
        training_log["val_dice"].append(val_metrics["dice"])
        training_log["lr"].append(current_lr)

        # Save best model by val IoU
        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            save_checkpoint(
                model,
                str(best_path),
                extra={
                    "epoch": epoch,
                    "best_iou": best_iou,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
            )
            logger.info("New best model! Val IoU: %.4f", best_iou)

        # Save intermediate log JSON (overwrite each epoch)
        with open(output_dir / "training_log.json", "w") as f:
            json.dump(
                {
                    "args": vars(args),
                    "log": training_log,
                    "best_iou": best_iou,
                    "best_epoch": epoch if val_metrics["iou"] == best_iou else None,
                },
                f,
                indent=2,
            )

    # Save final model
    save_checkpoint(
        model,
        str(final_path),
        extra={
            "epoch": args.epochs - 1,
            "best_iou": best_iou,
            "args": vars(args),
            "optimizer_state_dict": optimizer.state_dict(),
        },
    )

    # Final training log
    with open(output_dir / "training_log.json", "w") as f:
        json.dump(
            {
                "args": vars(args),
                "log": training_log,
                "best_iou": best_iou,
                "best_path": str(best_path),
                "final_path": str(final_path),
            },
            f,
            indent=2,
        )

    writer.close()
    logger.info("Training complete.")
    logger.info("Best val IoU: %.4f (saved to %s)", best_iou, best_path)
    logger.info("Final model: %s", final_path)
    logger.info("Training log: %s", output_dir / "training_log.json")


if __name__ == "__main__":
    main()
