"""
utils/deep_learning/datasets.py
-------------------------------
PyTorch Dataset and DataLoader abstractions for ARTEMIS v2 deep learning models.
Supports:
    - FinancialSequenceDataset: Numerical 3D time-series sequences
    - CandlestickImageDataset: Vision-based 2D candlestick charts
    - MultimodalDataset: Joint numerical, sentiment, and visual modalities with zero-masking
    - get_dataloaders: Chronological (leak-free) train/val DataLoader construction
    - get_image_transforms: Torchvision image pre-processing pipelines
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Optional, List, Tuple, Union, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image

# Add project root to path for config access
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import torchvision.transforms as transforms
except ImportError:
    transforms = None

try:
    import config_dl
except ImportError:
    config_dl = None

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. FinancialSequenceDataset
# ─────────────────────────────────────────────────────────────────────────────

class FinancialSequenceDataset(Dataset):
    """
    PyTorch Dataset for numerical financial time-series sequences.

    Input features shape: (N_samples, seq_len, N_features)
    Target labels shape:   (N_samples,)
    """

    def __init__(
        self,
        X: Union[np.ndarray, torch.Tensor],
        y: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
    ):
        """
        Args:
            X: 3D sequence array of shape (N, seq_len, features).
            y: 1D target array of shape (N,), or None for test inference.
        """
        if torch.is_tensor(X):
            self.X = X.clone().detach().float()
        else:
            self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)

        if y is not None:
            if torch.is_tensor(y):
                self.y = y.clone().detach()
            else:
                y_arr = np.asarray(y)
                # Use LongTensor for integer classification, FloatTensor for regression
                if np.issubdtype(y_arr.dtype, np.integer) or np.issubdtype(y_arr.dtype, bool):
                    self.y = torch.as_tensor(y_arr, dtype=torch.long)
                else:
                    self.y = torch.as_tensor(y_arr, dtype=torch.float32)

            if len(self.X) != len(self.y):
                raise ValueError(
                    f"Mismatch between X length ({len(self.X)}) and y length ({len(self.y)})"
                )
        else:
            self.y = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2. CandlestickImageDataset
# ─────────────────────────────────────────────────────────────────────────────

class CandlestickImageDataset(Dataset):
    """
    PyTorch Dataset for candlestick chart images generated from OHLCV data.
    """

    def __init__(
        self,
        image_paths: List[str],
        labels: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        transform: Optional[Any] = None,
    ):
        """
        Args:
            image_paths (list of str): Absolute or relative paths to chart images.
            labels (list/array, optional): Target labels corresponding to each chart.
            transform (callable, optional): torchvision transform pipeline.
        """
        self.image_paths = list(image_paths)
        self.transform = transform

        if labels is not None:
            if torch.is_tensor(labels):
                self.labels = labels.clone().detach()
            else:
                labels_arr = np.asarray(labels)
                if np.issubdtype(labels_arr.dtype, np.integer) or np.issubdtype(labels_arr.dtype, bool):
                    self.labels = torch.as_tensor(labels_arr, dtype=torch.long)
                else:
                    self.labels = torch.as_tensor(labels_arr, dtype=torch.float32)

            if len(self.image_paths) != len(self.labels):
                raise ValueError(
                    f"Mismatch between images ({len(self.image_paths)}) and labels ({len(self.labels)})"
                )
        else:
            self.labels = None

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        path = self.image_paths[idx]
        img = None

        if os.path.exists(path):
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:
                log.warning("Could not load image '%s': %s. Using blank fallback.", path, e)

        if img is None:
            img = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform is not None:
            img_tensor = self.transform(img)
        else:
            if transforms is not None:
                img_tensor = transforms.ToTensor()(img)
            else:
                img_arr = np.array(img, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)

        if self.labels is not None:
            return img_tensor, self.labels[idx]
        return img_tensor


# ─────────────────────────────────────────────────────────────────────────────
# 3. MultimodalDataset
# ─────────────────────────────────────────────────────────────────────────────

class MultimodalDataset(Dataset):
    """
    Multimodal Dataset combining:
        1. Numerical time-series features: (N, seq_len, n_features)
        2. Text/Sentiment FinBERT embeddings: (N, finbert_dim)
        3. Visual candlestick chart images:   (N, 3, H, W)
        4. Target labels:                     (N,)

    Any modality can be None or partially missing. Missing modalities are masked
    with zero tensors, and a boolean availability mask tensor [has_num, has_text, has_img]
    is returned with every sample.
    """

    def __init__(
        self,
        numerical_data: Optional[Union[np.ndarray, torch.Tensor]] = None,
        text_embeddings: Optional[Union[np.ndarray, torch.Tensor]] = None,
        image_paths: Optional[List[Optional[str]]] = None,
        labels: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        transform: Optional[Any] = None,
        seq_len: int = 60,
        num_features: int = 10,
        text_dim: int = 768,
        image_size: int = 224,
    ):
        """
        Args:
            numerical_data: Array of shape (N, seq_len, features) or None.
            text_embeddings: Array of shape (N, text_dim) or None.
            image_paths: List of file paths of length N, or None.
            labels: Target labels of length N.
            transform: torchvision image transform pipeline.
            seq_len: Default sequence length for placeholder tensors.
            num_features: Default numerical feature count for placeholders.
            text_dim: Default text embedding dimension (768 for FinBERT).
            image_size: Spatial dimension for image tensors (e.g. 224).
        """
        # Determine dataset length from available modalities
        lengths = [
            len(arg) for arg in (numerical_data, text_embeddings, image_paths, labels)
            if arg is not None
        ]
        if not lengths:
            raise ValueError("At least one modality or label array must be provided.")
        self.length = lengths[0]

        # 1. Numerical sequences
        if numerical_data is not None:
            if torch.is_tensor(numerical_data):
                self.numerical = numerical_data.clone().detach().float()
            else:
                self.numerical = torch.as_tensor(np.asarray(numerical_data), dtype=torch.float32)
            self.seq_len = self.numerical.shape[1]
            self.num_features = self.numerical.shape[2]
            self.has_numerical = True
        else:
            self.numerical = None
            self.seq_len = seq_len
            self.num_features = num_features
            self.has_numerical = False

        # 2. Text / FinBERT embeddings
        if text_embeddings is not None:
            if torch.is_tensor(text_embeddings):
                self.text = text_embeddings.clone().detach().float()
            else:
                self.text = torch.as_tensor(np.asarray(text_embeddings), dtype=torch.float32)
            self.text_dim = self.text.shape[1]
            self.has_text = True
        else:
            self.text = None
            self.text_dim = text_dim
            self.has_text = False

        # 3. Candlestick images
        if image_paths is not None:
            self.image_paths = list(image_paths)
            self.has_image = True
        else:
            self.image_paths = None
            self.has_image = False

        # 4. Labels
        if labels is not None:
            if torch.is_tensor(labels):
                self.labels = labels.clone().detach()
            else:
                arr = np.asarray(labels)
                if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, bool):
                    self.labels = torch.as_tensor(arr, dtype=torch.long)
                else:
                    self.labels = torch.as_tensor(arr, dtype=torch.float32)
        else:
            self.labels = None

        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 1. Numerical item
        if self.has_numerical and self.numerical is not None:
            num_tensor = self.numerical[idx]
            has_num = True
        else:
            num_tensor = torch.zeros((self.seq_len, self.num_features), dtype=torch.float32)
            has_num = False

        # 2. Text item
        if self.has_text and self.text is not None:
            txt_tensor = self.text[idx]
            has_txt = True
        else:
            txt_tensor = torch.zeros((self.text_dim,), dtype=torch.float32)
            has_txt = False

        # 3. Image item
        has_img = False
        img_tensor = None
        if self.has_image and self.image_paths is not None:
            p = self.image_paths[idx]
            if p is not None and os.path.exists(p):
                try:
                    img = Image.open(p).convert("RGB")
                    if self.transform is not None:
                        img_tensor = self.transform(img)
                    elif transforms is not None:
                        img_tensor = transforms.ToTensor()(img)
                    else:
                        arr = np.array(img, dtype=np.float32) / 255.0
                        img_tensor = torch.from_numpy(arr).permute(2, 0, 1)
                    has_img = True
                except Exception as e:
                    log.warning("Failed loading image '%s': %s", p, e)

        if img_tensor is None:
            img_tensor = torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)
            has_img = False

        # 4. Target label
        if self.labels is not None:
            label_tensor = self.labels[idx]
        else:
            label_tensor = torch.tensor(0, dtype=torch.long)

        # 5. Availability mask
        mask_tensor = torch.tensor([has_num, has_txt, has_img], dtype=torch.bool)

        return {
            "numerical": num_tensor,
            "text": txt_tensor,
            "image": img_tensor,
            "label": label_tensor,
            "mask": mask_tensor,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 4. DataLoader Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    dataset: Dataset,
    batch_size: int = 64,
    val_split: Optional[float] = None,
    shuffle_train: bool = False,
    num_workers: int = 0,
) -> Union[DataLoader, Tuple[DataLoader, DataLoader]]:
    """
    Constructs PyTorch DataLoaders. For time-series tasks, train data is NOT shuffled
    by default to maintain causal sequence ordering.

    Args:
        dataset (Dataset): FinancialSequenceDataset, CandlestickImageDataset, or MultimodalDataset.
        batch_size (int): Batch size.
        val_split (float, optional): Fraction of the tail end of the dataset to allocate to validation.
        shuffle_train (bool): Whether to shuffle train set (default False for time-series).
        num_workers (int): DataLoader worker processes (default 0 for CPU/Windows safety).

    Returns:
        DataLoader or tuple (train_loader, val_loader) if val_split is provided.
    """
    if val_split is None:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    if val_split <= 0.0 or val_split >= 1.0:
        raise ValueError(f"val_split must be in the open interval (0.0, 1.0), got {val_split}")

    total_len = len(dataset)
    n_val = int(total_len * val_split)
    n_train = total_len - n_val

    # Chronological contiguous split — no shuffling of indices
    train_indices = list(range(0, n_train))
    val_indices = list(range(n_train, total_len))

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    log.info(
        "DataLoaders created: Train batches=%d (N=%d), Val batches=%d (N=%d), BatchSize=%d",
        len(train_loader), len(train_subset),
        len(val_loader), len(val_subset),
        batch_size,
    )
    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# 5. Image Transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_image_transforms(image_size: int = 224, train: bool = True) -> Any:
    """
    Returns torchvision transforms for candlestick chart images.

    Args:
        image_size (int): Target width and height (default: 224).
        train (bool): If True, applies data augmentations (RandomHorizontalFlip, ColorJitter).
                      If False, applies standard resize and ImageNet normalisation.

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    if transforms is None:
        raise ImportError("torchvision is required for get_image_transforms. Please install torchvision.")

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
