"""
HellaSwag Multiple-Choice Classification with xLSTM, mLSTM, and sLSTM
=======================================================================
This project trains and compares three xLSTM-based classification models
on the HellaSwag commonsense reasoning benchmark:

  - xLSTM : Hybrid stack alternating mLSTM and sLSTM blocks
  - mLSTM : Matrix-LSTM (attention-like, parallelisable)
  - sLSTM : Scalar-LSTM (classical recurrence with enhanced gating)

Task:
  Given an activity context and four candidate endings, predict the index
  (0-3) of the most plausible continuation — a 4-way classification task.

Metrics tracked per model:
  Accuracy, F1 (macro), Precision (macro), Recall (macro),
  MCC (Matthews Correlation Coefficient), training/validation loss curves.

Usage:
  python xlstm_hellaswag_classification.py
  python xlstm_hellaswag_classification.py --epochs 10 --batch_size 32 --quick_test

Requirements:
  pip install xlstm datasets transformers torch torchmetrics
      matplotlib seaborn scikit-learn
"""

# ---------------------------------------------------------------------------
# Standard-library imports
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
)
from torch.utils.data import DataLoader, Dataset
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

# xLSTM imports — we use the public xlstm package (pip install xlstm)
from xlstm import (
    FeedForwardConfig,
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    sLSTMBlockConfig,
    sLSTMLayerConfig,
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
)

# ---------------------------------------------------------------------------
# Optional: HuggingFace datasets / tokeniser
# ---------------------------------------------------------------------------
try:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    warnings.warn(
        "HuggingFace 'datasets' / 'transformers' not found. "
        "Falling back to synthetic HellaSwag-shaped data.",
        stacklevel=2,
    )

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Suppress noisy third-party warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic (slight performance cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Hyperparameter / configuration dataclass
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """
    Central configuration for the entire experiment.

    All mutable defaults use `field(default_factory=...)` so that multiple
    Config instances never share the same list object.
    """

    # ---- Data -----------------------------------------------------------
    dataset_name: str = "Rowan/hellaswag"
    max_seq_len: int = 64  # tokens per concatenated text sequence
    num_classes: int = 4  # HellaSwag always has 4 candidates
    train_size: int = 3000  # samples drawn for training
    val_size: int = 500  # samples used for validation
    test_size: int = 500  # samples used for final evaluation
    vocab_size: int = 8000  # vocabulary size for char/word tokeniser

    # ---- Model ----------------------------------------------------------
    embedding_dim: int = 128  # embedding dimension (must be divisible by num_heads)
    num_blocks: int = 3  # number of xLSTM blocks in the stack
    num_heads: int = 4  # attention/recurrence heads
    dropout: float = 0.1

    # ---- Training -------------------------------------------------------
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0  # gradient clipping max-norm
    warmup_steps: int = 100

    # ---- Runtime --------------------------------------------------------
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    num_workers: int = 0  # DataLoader workers (0 = main process)
    output_dir: str = "xlstm_results"
    save_best: bool = True

    def __post_init__(self) -> None:
        """Validate configuration values after initialisation."""
        assert self.embedding_dim % self.num_heads == 0, (
            f"embedding_dim ({self.embedding_dim}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )
        assert self.num_classes > 1, "num_classes must be > 1"
        assert 0.0 <= self.dropout < 1.0, "dropout must be in [0, 1)"
        assert self.max_seq_len > 0, "max_seq_len must be positive"
        os.makedirs(self.output_dir, exist_ok=True)


# ---------------------------------------------------------------------------
# Simple word-level tokeniser (no external dependencies)
# ---------------------------------------------------------------------------
class SimpleTokenizer:
    """
    Minimal word-level tokeniser used as a fallback when the HuggingFace
    tokeniser is not available or when we want a fully self-contained run.

    Vocabulary is built from the training corpus (fit-on-corpus style).
    Unknown tokens are mapped to a dedicated <UNK> index.
    """

    PAD_TOKEN: str = "<PAD>"
    UNK_TOKEN: str = "<UNK>"

    def __init__(self, vocab_size: int = 8000) -> None:
        self.vocab_size = vocab_size
        # Special tokens always occupy indices 0 and 1
        self.token2idx: Dict[str, int] = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
        }
        self.idx2token: Dict[int, str] = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self._is_fitted: bool = False

    def fit(self, texts: List[str]) -> "SimpleTokenizer":
        """
        Build vocabulary from a list of raw text strings.
        Keeps the top (vocab_size - 2) most frequent tokens.
        """
        from collections import Counter

        counter: Counter = Counter()
        for text in texts:
            counter.update(text.lower().split())

        # Reserve slots 0 and 1 for special tokens
        for rank, (token, _) in enumerate(
            counter.most_common(self.vocab_size - 2), start=2
        ):
            self.token2idx[token] = rank
            self.idx2token[rank] = token

        self._is_fitted = True
        logger.info("Tokeniser fitted | vocab_size=%d", len(self.token2idx))
        return self

    def encode(self, text: str, max_len: int) -> List[int]:
        """
        Encode a string to a zero-padded integer list of length `max_len`.
        Truncates long sequences from the right.
        """
        if not self._is_fitted:
            raise RuntimeError("Tokeniser must be fitted before encoding.")
        unk = self.token2idx[self.UNK_TOKEN]
        ids = [self.token2idx.get(w, unk) for w in text.lower().split()]
        # Truncate to max_len
        ids = ids[:max_len]
        # Right-pad with PAD index (0)
        ids += [0] * (max_len - len(ids))
        return ids

    @property
    def pad_token_id(self) -> int:
        """Return the padding token index."""
        return 0


# ---------------------------------------------------------------------------
# Synthetic HellaSwag data generator (used when HF is unavailable / offline)
# ---------------------------------------------------------------------------
def generate_synthetic_hellaswag(
    n: int,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    """
    Generate `n` synthetic HellaSwag-shaped samples for offline testing.

    Each sample mirrors the real HellaSwag format:
      - 'ctx'      : activity context string
      - 'endings'  : list of 4 candidate continuation strings
      - 'label'    : integer in [0, 3] — index of the correct ending

    The texts are randomly assembled from vocabulary pools to simulate
    varying token distributions without semantic meaning.
    """
    rng = random.Random(seed)

    activities = [
        "A person is cooking dinner in the kitchen.",
        "Someone is riding a bicycle through the park.",
        "A student is studying for an exam.",
        "A dog is chasing a ball in the yard.",
        "Two people are having a conversation at a café.",
        "A mechanic is fixing a car engine.",
        "A painter is working on a landscape.",
        "Children are playing at the playground.",
        "A musician is practising guitar at home.",
        "A doctor is examining a patient.",
    ]
    continuations_pool = [
        "They then proceed to complete the task successfully.",
        "Afterwards, everything turns out to be perfectly fine.",
        "The activity is interrupted by an unexpected event.",
        "A nearby observer watches with great interest.",
        "The process is finished and the result is admired.",
        "They stop to take a short break before continuing.",
        "An unforeseen complication arises and must be resolved.",
        "The surroundings change dramatically in a short time.",
    ]

    samples: List[Dict[str, Any]] = []
    for _ in range(n):
        ctx = (
            rng.choice(activities)
            + " "
            + " ".join(
                rng.choices(["then", "and", "while", "before", "after", "slowly"], k=5)
            )
        )
        endings = rng.sample(continuations_pool, k=4)
        label = rng.randint(0, 3)
        samples.append({"ctx": ctx, "endings": endings, "label": label})

    return samples


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class HellaSwagDataset(Dataset):
    """
    PyTorch Dataset for HellaSwag multiple-choice classification.

    Each item returns:
      input_ids  : LongTensor of shape (max_seq_len,)
      label      : LongTensor scalar in {0, 1, 2, 3}

    The input is built by concatenating the activity context with all four
    candidate endings, separated by a [SEP]-like space token, then tokenised.
    """

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        tokenizer: SimpleTokenizer,
        max_seq_len: int,
    ) -> None:
        """
        Parameters
        ----------
        samples      : List of HellaSwag-format dicts (ctx, endings, label).
        tokenizer    : Fitted SimpleTokenizer instance.
        max_seq_len  : Token length to pad/truncate to.
        """
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Concatenate context + all four endings as a single sequence.
        # This encoding is computationally cheap and makes the sequence
        # contain all relevant information for a classification decision.
        text = sample["ctx"] + " [SEP] " + " [SEP] ".join(sample["endings"])

        input_ids = self.tokenizer.encode(text, max_len=self.max_seq_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "label": torch.tensor(int(sample["label"]), dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_hellaswag_data(
    cfg: Config,
) -> Tuple[List[Dict], List[Dict], List[Dict], SimpleTokenizer]:
    """
    Load (or generate) HellaSwag data, build a tokeniser, and return
    train / validation / test splits together with the fitted tokeniser.

    Strategy:
      1. Try to load from HuggingFace `datasets` (requires internet access).
      2. If unavailable, fall back to synthetic data generation.

    Returns
    -------
    train_samples, val_samples, test_samples, tokenizer
    """
    if HF_AVAILABLE:
        try:
            logger.info("Loading HellaSwag from HuggingFace …")
            hf_train = load_dataset(cfg.dataset_name, split="train")
            hf_val = load_dataset(cfg.dataset_name, split="validation")

            def _convert(row: Dict) -> Dict:
                """Normalise a raw HF row to our internal format."""
                return {
                    "ctx": row["ctx"],
                    "endings": row["endings"],
                    # HF stores label as a string "0"–"3"
                    "label": int(row["label"]),
                }

            # Shuffle and slice to requested sizes for fast iteration
            hf_train = hf_train.shuffle(seed=SEED).select(
                range(min(cfg.train_size + cfg.val_size, len(hf_train)))
            )
            hf_val = hf_val.shuffle(seed=SEED).select(
                range(min(cfg.test_size, len(hf_val)))
            )

            all_train = [_convert(r) for r in hf_train]
            train_samples = all_train[: cfg.train_size]
            val_samples = all_train[cfg.train_size : cfg.train_size + cfg.val_size]
            test_samples = [_convert(r) for r in hf_val][: cfg.test_size]

            logger.info(
                "HF data loaded | train=%d val=%d test=%d",
                len(train_samples),
                len(val_samples),
                len(test_samples),
            )
        except Exception as exc:
            logger.warning("HF loading failed (%s). Using synthetic data.", exc)
            train_samples, val_samples, test_samples = _make_synthetic_splits(cfg)
    else:
        train_samples, val_samples, test_samples = _make_synthetic_splits(cfg)

    # ---- Build tokeniser on training corpus ----------------------------
    tokenizer = SimpleTokenizer(vocab_size=cfg.vocab_size)
    all_texts = [s["ctx"] + " " + " ".join(s["endings"]) for s in train_samples]
    tokenizer.fit(all_texts)

    return train_samples, val_samples, test_samples, tokenizer


def _make_synthetic_splits(
    cfg: Config,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Generate synthetic train / val / test splits (offline fallback)."""
    logger.info("Generating synthetic HellaSwag data …")
    total = cfg.train_size + cfg.val_size + cfg.test_size
    all_data = generate_synthetic_hellaswag(total, seed=SEED)
    train_samples = all_data[: cfg.train_size]
    val_samples = all_data[cfg.train_size : cfg.train_size + cfg.val_size]
    test_samples = all_data[cfg.train_size + cfg.val_size :]
    return train_samples, val_samples, test_samples


def build_dataloaders(
    train_samples: List[Dict],
    val_samples: List[Dict],
    test_samples: List[Dict],
    tokenizer: SimpleTokenizer,
    cfg: Config,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Wrap sample lists into PyTorch DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    train_ds = HellaSwagDataset(train_samples, tokenizer, cfg.max_seq_len)
    val_ds = HellaSwagDataset(val_samples, tokenizer, cfg.max_seq_len)
    test_ds = HellaSwagDataset(test_samples, tokenizer, cfg.max_seq_len)

    common_kwargs: Dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": cfg.device == "cuda",
    }

    train_loader = DataLoader(train_ds, shuffle=True, **common_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_kwargs)

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# xLSTM-based classifier — single shared architecture, different block configs
# ---------------------------------------------------------------------------
def build_xlstm_classifier(
    cfg: Config,
    model_type: str,
) -> nn.Module:
    """
    Construct a sequence classifier backed by an xLSTM block stack.

    Architecture
    ------------
      Embedding → xLSTM stack → mean pool → dropout → linear head

    Parameters
    ----------
    cfg        : Experiment configuration.
    model_type : One of 'xlstm', 'mlstm', 'slstm'.
                 Controls which block types populate the stack.

    Returns
    -------
    nn.Sequential-like module ready for training.
    """
    # --- Validate model type ---
    valid_types = {"xlstm", "mlstm", "slstm"}
    if model_type not in valid_types:
        raise ValueError(f"model_type must be one of {valid_types}, got '{model_type}'")

    # --- Block configurations ---
    mlstm_cfg = mLSTMBlockConfig(
        mlstm=mLSTMLayerConfig(
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            context_length=cfg.max_seq_len,
        )
    )
    slstm_cfg = sLSTMBlockConfig(
        slstm=sLSTMLayerConfig(
            num_heads=cfg.num_heads,
            backend="vanilla",  # "cuda" requires CUDA toolkit >= 11.8
            dropout=cfg.dropout,
        ),
        feedforward=FeedForwardConfig(dropout=cfg.dropout),
    )

    # --- Stack configuration per model type ---
    if model_type == "xlstm":
        # Hybrid: alternate mLSTM and sLSTM blocks.
        # sLSTM is placed at every odd block index (0-based).
        slstm_positions = list(range(1, cfg.num_blocks, 2))
        stack_cfg = xLSTMBlockStackConfig(
            mlstm_block=mlstm_cfg,
            slstm_block=slstm_cfg,
            context_length=cfg.max_seq_len,
            num_blocks=cfg.num_blocks,
            embedding_dim=cfg.embedding_dim,
            add_post_blocks_norm=True,
            dropout=cfg.dropout,
            slstm_at=slstm_positions,
        )
    elif model_type == "mlstm":
        # Pure mLSTM stack — no sLSTM blocks
        stack_cfg = xLSTMBlockStackConfig(
            mlstm_block=mlstm_cfg,
            context_length=cfg.max_seq_len,
            num_blocks=cfg.num_blocks,
            embedding_dim=cfg.embedding_dim,
            add_post_blocks_norm=True,
            dropout=cfg.dropout,
            slstm_at=[],  # empty list = no sLSTM blocks
        )
    else:  # slstm
        # Pure sLSTM stack — all blocks are sLSTM
        stack_cfg = xLSTMBlockStackConfig(
            slstm_block=slstm_cfg,
            context_length=cfg.max_seq_len,
            num_blocks=cfg.num_blocks,
            embedding_dim=cfg.embedding_dim,
            add_post_blocks_norm=True,
            dropout=cfg.dropout,
            slstm_at="all",
        )

    # --- Assemble the full model as an nn.Module subclass ---------------
    # We use a small wrapper class here (the only place where a class is
    # genuinely needed — nn.Module requires override of forward()).
    class _XLSTMClassifier(nn.Module):
        """
        Thin wrapper that composes:
          embedding → xLSTM stack → mean pooling → classification head
        """

        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(
                cfg.vocab_size, cfg.embedding_dim, padding_idx=0
            )
            # Scale embeddings to prevent vanishing in early layers
            self.embed_scale = cfg.embedding_dim**0.5
            self.xlstm_stack = xLSTMBlockStack(stack_cfg)
            self.dropout = nn.Dropout(cfg.dropout)
            self.classifier = nn.Linear(cfg.embedding_dim, cfg.num_classes)
            self._init_weights()

        def _init_weights(self) -> None:
            """Xavier-uniform initialisation for the classifier head."""
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            """
            Forward pass.

            Parameters
            ----------
            input_ids : LongTensor of shape (batch, seq_len)

            Returns
            -------
            logits : FloatTensor of shape (batch, num_classes)
            """
            # Embed tokens and scale
            x = self.embedding(input_ids) * self.embed_scale  # (B, T, D)

            # xLSTM contextualisation
            x = self.xlstm_stack(x)  # (B, T, D)

            # Mean pooling over the sequence dimension
            # (ignoring padding would require an attention mask; omitted for clarity)
            x = x.mean(dim=1)  # (B, D)

            x = self.dropout(x)
            logits = self.classifier(x)  # (B, C)
            return logits

    model = _XLSTMClassifier()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Built '%s' model | trainable params: %s", model_type, f"{n_params:,}")
    return model


# ---------------------------------------------------------------------------
# Learning-rate scheduler (linear warmup + cosine decay)
# ---------------------------------------------------------------------------
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Build a linear-warmup + cosine-decay learning rate schedule.

    The LR increases linearly from 0 to peak during `warmup_steps`,
    then decays following a cosine curve down to ~0 at `total_steps`.
    """
    import math

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup phase
            return float(current_step) / max(1, warmup_steps)
        # Cosine decay phase
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def build_metric_collection(num_classes: int, device: str) -> MetricCollection:
    """
    Create a TorchMetrics MetricCollection tracking the four core metrics:
    Accuracy, F1 (macro), Precision (macro), Recall (macro).
    """
    return MetricCollection(
        {
            "accuracy": MulticlassAccuracy(num_classes=num_classes),
            "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
            "precision": MulticlassPrecision(num_classes=num_classes, average="macro"),
            "recall": MulticlassRecall(num_classes=num_classes, average="macro"),
        }
    ).to(device)


# ---------------------------------------------------------------------------
# Training and evaluation loops
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    criterion: nn.Module,
    metrics: MetricCollection,
    cfg: Config,
) -> Dict[str, float]:
    """
    Run a single training epoch.

    Returns
    -------
    dict with keys: loss, accuracy, f1, precision, recall
    """
    model.train()
    metrics.reset()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        input_ids: torch.Tensor = batch["input_ids"].to(cfg.device)
        labels: torch.Tensor = batch["label"].to(cfg.device)

        optimizer.zero_grad(set_to_none=True)  # slightly faster than zero_grad()

        logits = model(input_ids)
        loss = criterion(logits, labels)

        loss.backward()

        # Gradient clipping prevents exploding gradients in deep recurrent nets
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()
        scheduler.step()

        # Accumulate metrics (TorchMetrics handles reduction automatically)
        preds = logits.argmax(dim=-1)
        metrics.update(preds, labels)

        total_loss += loss.item()
        n_batches += 1

    result = metrics.compute()
    return {
        "loss": total_loss / max(1, n_batches),
        "accuracy": result["accuracy"].item(),
        "f1": result["f1"].item(),
        "precision": result["precision"].item(),
        "recall": result["recall"].item(),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    metrics: MetricCollection,
    cfg: Config,
) -> Dict[str, float]:
    """
    Evaluate `model` on `loader` without gradient computation.

    Returns
    -------
    dict with keys: loss, accuracy, f1, precision, recall
    """
    model.eval()
    metrics.reset()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(cfg.device)
        labels = batch["label"].to(cfg.device)

        logits = model(input_ids)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=-1)
        metrics.update(preds, labels)

        total_loss += loss.item()
        n_batches += 1

    result = metrics.compute()
    return {
        "loss": total_loss / max(1, n_batches),
        "accuracy": result["accuracy"].item(),
        "f1": result["f1"].item(),
        "precision": result["precision"].item(),
        "recall": result["recall"].item(),
    }


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect all ground-truth labels and model predictions from `loader`.

    Returns
    -------
    (y_true, y_pred) as 1-D numpy arrays of integer class indices.
    """
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(cfg.device)
        labels = batch["label"]

        logits = model(input_ids)
        preds = logits.argmax(dim=-1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    return np.array(all_labels), np.array(all_preds)


# ---------------------------------------------------------------------------
# Full training pipeline for one model
# ---------------------------------------------------------------------------
def train_model(
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Full training pipeline: build model → train → track history.

    Parameters
    ----------
    model_type   : 'xlstm', 'mlstm', or 'slstm'
    train_loader : DataLoader for the training split
    val_loader   : DataLoader for the validation split
    cfg          : Experiment configuration

    Returns
    -------
    (trained_model, history)
    where history maps metric names to per-epoch lists for both
    'train_*' and 'val_*' variants.
    """
    logger.info("=" * 60)
    logger.info("Training model: %s", model_type.upper())
    logger.info("=" * 60)

    model = build_xlstm_classifier(cfg, model_type).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.999),
    )

    total_steps = cfg.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, cfg.warmup_steps, total_steps)

    # Label-smoothed cross-entropy reduces overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    train_metrics = build_metric_collection(cfg.num_classes, cfg.device)
    val_metrics = build_metric_collection(cfg.num_classes, cfg.device)

    # Initialise history dictionary
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_f1": [],
        "val_f1": [],
        "train_precision": [],
        "val_precision": [],
        "train_recall": [],
        "val_recall": [],
        "lr": [],
    }

    best_val_acc: float = 0.0
    best_state: Optional[Dict] = None

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            train_metrics,
            cfg,
        )
        val_result = evaluate(
            model,
            val_loader,
            criterion,
            val_metrics,
            cfg,
        )

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        # Record history
        for key, val in train_result.items():
            history[f"train_{key}"].append(val)
        for key, val in val_result.items():
            history[f"val_{key}"].append(val)
        history["lr"].append(current_lr)

        logger.info(
            "[%s] Epoch %2d/%d | %.1fs | "
            "train_loss=%.4f  val_loss=%.4f | "
            "val_acc=%.4f  val_f1=%.4f | lr=%.2e",
            model_type.upper(),
            epoch,
            cfg.epochs,
            elapsed,
            train_result["loss"],
            val_result["loss"],
            val_result["accuracy"],
            val_result["f1"],
            current_lr,
        )

        # Save the state dict of the best-performing checkpoint
        if cfg.save_best and val_result["accuracy"] > best_val_acc:
            best_val_acc = val_result["accuracy"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore the best checkpoint for final evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(
            "[%s] Restored best checkpoint (val_acc=%.4f)",
            model_type.upper(),
            best_val_acc,
        )

    return model, history


# ---------------------------------------------------------------------------
# Final test-set evaluation
# ---------------------------------------------------------------------------
def final_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    model_type: str,
    cfg: Config,
) -> Dict[str, Any]:
    """
    Compute final test metrics including MCC and per-class statistics.

    Returns
    -------
    dict with keys: accuracy, f1, precision, recall, mcc,
                    confusion_matrix, classification_report
    """
    criterion = nn.CrossEntropyLoss()
    test_metrics = build_metric_collection(cfg.num_classes, cfg.device)

    test_result = evaluate(model, test_loader, criterion, test_metrics, cfg)
    y_true, y_pred = collect_predictions(model, test_loader, cfg)

    mcc = matthews_corrcoef(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=[f"Class {i}" for i in range(cfg.num_classes)],
    )

    logger.info("\n[%s] Test Results:", model_type.upper())
    logger.info("  Accuracy  : %.4f", test_result["accuracy"])
    logger.info("  F1 (macro): %.4f", test_result["f1"])
    logger.info("  Precision : %.4f", test_result["precision"])
    logger.info("  Recall    : %.4f", test_result["recall"])
    logger.info("  MCC       : %.4f", mcc)
    logger.info("\n%s", report)

    return {
        **test_result,
        "mcc": mcc,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------
def _apply_style() -> None:
    """Apply a consistent dark-grid seaborn style to all subsequent plots."""
    sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "figure.facecolor": "#1a1a2e",
            "axes.facecolor": "#16213e",
            "axes.edgecolor": "#4a4a8a",
            "axes.labelcolor": "#e0e0e0",
            "xtick.color": "#e0e0e0",
            "ytick.color": "#e0e0e0",
            "text.color": "#e0e0e0",
            "grid.color": "#2a2a5a",
            "grid.linewidth": 0.6,
        }
    )


# Colour palette per model (consistent across all plots)
MODEL_COLORS: Dict[str, str] = {
    "xlstm": "#f72585",  # vivid pink
    "mlstm": "#4cc9f0",  # sky blue
    "slstm": "#4ade80",  # mint green
}


def plot_training_curves(
    histories: Dict[str, Dict[str, List[float]]],
    output_dir: str,
) -> None:
    """
    Plot training and validation loss / accuracy curves for all three models
    on a single figure with 2 × 2 subplots.
    """
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Curves — xLSTM vs mLSTM vs sLSTM", fontsize=15, y=1.01)

    metrics_to_plot = [
        ("train_loss", "val_loss", "Loss", axes[0, 0]),
        ("train_accuracy", "val_accuracy", "Accuracy", axes[0, 1]),
        ("train_f1", "val_f1", "F1 Score (macro)", axes[1, 0]),
        ("lr", None, "Learning Rate", axes[1, 1]),
    ]

    for train_key, val_key, title, ax in metrics_to_plot:
        for model_name, hist in histories.items():
            color = MODEL_COLORS[model_name]
            epochs = range(1, len(hist[train_key]) + 1)

            ax.plot(
                epochs,
                hist[train_key],
                color=color,
                linewidth=2,
                label=f"{model_name.upper()} train",
                linestyle="-",
            )
            if val_key and val_key in hist:
                ax.plot(
                    epochs,
                    hist[val_key],
                    color=color,
                    linewidth=2,
                    label=f"{model_name.upper()} val",
                    linestyle="--",
                    alpha=0.75,
                )

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8, ncol=2)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        if train_key == "lr":
            ax.set_yscale("log")

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_confusion_matrices(
    results: Dict[str, Dict[str, Any]],
    num_classes: int,
    output_dir: str,
) -> None:
    """
    Plot a normalised confusion matrix for each model side-by-side.
    """
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Normalised Confusion Matrices (Test Set)", fontsize=14)

    class_labels = [f"C{i}" for i in range(num_classes)]
    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    for ax, (model_name, result) in zip(axes, results.items()):
        cm = result["confusion_matrix"].astype(float)
        # Row-normalise so each cell shows the fraction of true-class samples
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        sns.heatmap(
            cm_norm,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            xticklabels=class_labels,
            yticklabels=class_labels,
            linewidths=0.5,
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(
            f"{model_name.upper()}  (acc={result['accuracy']:.3f})",
            color=MODEL_COLORS[model_name],
            fontsize=12,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrices.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_metric_comparison(
    results: Dict[str, Dict[str, Any]],
    output_dir: str,
) -> None:
    """
    Grouped bar chart comparing all test-set metrics across the three models.
    """
    _apply_style()
    metric_keys = ["accuracy", "f1", "precision", "recall", "mcc"]
    metric_labels = ["Accuracy", "F1 (macro)", "Precision", "Recall", "MCC"]
    model_names = list(results.keys())

    n_metrics = len(metric_keys)
    n_models = len(model_names)
    x = np.arange(n_metrics)
    width = 0.25
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Model Comparison — Test Set Metrics", fontsize=14)

    for i, model_name in enumerate(model_names):
        values = [results[model_name].get(k, 0.0) for k in metric_keys]
        bars = ax.bar(
            x + offsets[i],
            values,
            width,
            label=model_name.upper(),
            color=MODEL_COLORS[model_name],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
        )
        # Annotate each bar with its numeric value
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#e0e0e0",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score")
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    plt.tight_layout()
    path = os.path.join(output_dir, "metric_comparison.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_radar_chart(
    results: Dict[str, Dict[str, Any]],
    output_dir: str,
) -> None:
    """
    Spider / radar chart visualising the multi-dimensional metric profile
    of each model.  MCC is rescaled from [-1, 1] to [0, 1] for plotting.
    """
    _apply_style()
    metric_keys = ["accuracy", "f1", "precision", "recall", "mcc"]
    metric_labels = ["Accuracy", "F1", "Precision", "Recall", "MCC\n(rescaled)"]
    n = len(metric_keys)

    # Angles for each axis of the radar
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    fig.suptitle("Radar Chart — Model Profiles", fontsize=14, y=1.02)
    ax.set_facecolor("#16213e")

    for model_name, result in results.items():
        values = []
        for k in metric_keys:
            v = result.get(k, 0.0)
            if k == "mcc":
                v = (v + 1) / 2  # rescale [-1, 1] → [0, 1]
            values.append(float(v))
        values += values[:1]  # close the polygon

        color = MODEL_COLORS[model_name]
        ax.plot(angles, values, color=color, linewidth=2, label=model_name.upper())
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="#aaaaaa")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)

    plt.tight_layout()
    path = os.path.join(output_dir, "radar_chart.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_loss_distribution(
    histories: Dict[str, Dict[str, List[float]]],
    output_dir: str,
) -> None:
    """
    KDE distribution of validation loss values across training epochs.
    Indicates training stability and convergence behaviour.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Validation Loss Distribution over Epochs", fontsize=13)

    for model_name, hist in histories.items():
        data = hist["val_loss"]
        sns.kdeplot(
            data,
            ax=ax,
            color=MODEL_COLORS[model_name],
            label=model_name.upper(),
            linewidth=2,
            fill=True,
            alpha=0.25,
        )

    ax.set_xlabel("Validation Loss")
    ax.set_ylabel("Density")
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "loss_distribution.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_per_class_f1(
    results: Dict[str, Dict[str, Any]],
    num_classes: int,
    output_dir: str,
) -> None:
    """
    Grouped bar chart of per-class F1 scores for every model.
    Highlights which classes are harder to classify.
    """
    from sklearn.metrics import f1_score

    _apply_style()
    class_labels = [f"Class {i}" for i in range(num_classes)]
    n_models = len(results)
    x = np.arange(num_classes)
    width = 0.25
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Per-Class F1 Score — Test Set", fontsize=13)

    for i, (model_name, result) in enumerate(results.items()):
        per_class_f1 = f1_score(
            result["y_true"],
            result["y_pred"],
            average=None,
            labels=list(range(num_classes)),
        )
        bars = ax.bar(
            x + offsets[i],
            per_class_f1,
            width,
            label=model_name.upper(),
            color=MODEL_COLORS[model_name],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, v in zip(bars, per_class_f1):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#e0e0e0",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 Score")
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "per_class_f1.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_training_time_comparison(
    training_times: Dict[str, float],
    output_dir: str,
) -> None:
    """
    Horizontal bar chart of total training time in seconds for each model.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.suptitle("Total Training Time Comparison", fontsize=13)

    models = list(training_times.keys())
    times = [training_times[m] for m in models]
    colors = [MODEL_COLORS[m] for m in models]

    bars = ax.barh(
        [m.upper() for m in models],
        times,
        color=colors,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )
    for bar, t in zip(bars, times):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{t:.1f}s",
            va="center",
            fontsize=10,
            color="#e0e0e0",
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_xlim(0, max(times) * 1.25)
    plt.tight_layout()
    path = os.path.join(output_dir, "training_time.png")
    plt.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------
def save_results_json(
    all_results: Dict[str, Dict[str, Any]],
    all_histories: Dict[str, Dict[str, List[float]]],
    output_dir: str,
) -> None:
    """
    Serialise test results and training histories to JSON for later analysis.
    NumPy arrays and non-serialisable values are converted automatically.
    """

    def _convert(obj: Any) -> Any:
        """Recursively convert numpy types to Python-native types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    serialisable: Dict[str, Any] = {}
    for model_name, result in all_results.items():
        serialisable[model_name] = {
            k: _convert(v)
            for k, v in result.items()
            if k not in ("y_true", "y_pred")  # exclude raw prediction arrays
        }

    path_results = os.path.join(output_dir, "test_results.json")
    path_history = os.path.join(output_dir, "training_history.json")

    with open(path_results, "w") as fh:
        json.dump(serialisable, fh, indent=2, default=_convert)
    with open(path_history, "w") as fh:
        json.dump(all_histories, fh, indent=2, default=_convert)

    logger.info("Saved: %s", path_results)
    logger.info("Saved: %s", path_history)


def print_final_summary(
    results: Dict[str, Dict[str, Any]],
    training_times: Dict[str, float],
) -> None:
    """
    Print a formatted comparison table of all test-set metrics to stdout.
    """
    header = f"\n{'=' * 70}\n{'FINAL COMPARISON TABLE':^70}\n{'=' * 70}"
    print(header)
    print(
        f"{'Model':<10} {'Accuracy':>10} {'F1':>10} {'Precision':>10} "
        f"{'Recall':>10} {'MCC':>10} {'Time(s)':>10}"
    )
    print("-" * 70)
    for model_name, result in results.items():
        t = training_times.get(model_name, 0.0)
        print(
            f"{model_name.upper():<10} "
            f"{result['accuracy']:>10.4f} "
            f"{result['f1']:>10.4f} "
            f"{result['precision']:>10.4f} "
            f"{result['recall']:>10.4f} "
            f"{result['mcc']:>10.4f} "
            f"{t:>10.1f}"
        )
    print("=" * 70)

    # Highlight the best model by accuracy
    best = max(results.items(), key=lambda x: x[1]["accuracy"])
    print(
        f"\n🏆  Best model by accuracy: {best[0].upper()} ({best[1]['accuracy']:.4f})\n"
    )


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for experiment configuration."""
    parser = argparse.ArgumentParser(
        description="xLSTM / mLSTM / sLSTM HellaSwag Classification"
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--num_blocks", type=int, default=3)
    parser.add_argument("--max_seq_len", type=int, default=64)
    parser.add_argument("--train_size", type=int, default=3000)
    parser.add_argument("--val_size", type=int, default=500)
    parser.add_argument("--test_size", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default="xlstm_results")
    parser.add_argument(
        "--quick_test",
        action="store_true",
        help="Run a minimal experiment (2 epochs, small data) to verify the pipeline.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """
    Orchestrate the full experiment:
      1. Parse args & build config
      2. Load / generate data
      3. Train xLSTM, mLSTM, and sLSTM models
      4. Evaluate on the test set
      5. Generate and save visualisations
    """
    set_seed(SEED)
    args = parse_args()

    # Build configuration — override defaults with CLI args
    cfg = Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        embedding_dim=args.embedding_dim,
        num_blocks=args.num_blocks,
        max_seq_len=args.max_seq_len,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        output_dir=args.output_dir,
    )

    if args.quick_test:
        # Reduce everything for a fast sanity-check run
        cfg.epochs = 2
        cfg.train_size = 300
        cfg.val_size = 100
        cfg.test_size = 100
        cfg.batch_size = 16
        cfg.num_blocks = 2
        logger.info("Quick-test mode active — using reduced data and epochs.")

    logger.info("Device: %s", cfg.device)
    logger.info("Config: %s", cfg)

    # ---- 1. Data --------------------------------------------------------
    train_samples, val_samples, test_samples, tokenizer = load_hellaswag_data(cfg)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_samples, val_samples, test_samples, tokenizer, cfg
    )

    # ---- 2. Train all three models -------------------------------------
    model_types = ["xlstm", "mlstm", "slstm"]
    all_models: Dict[str, nn.Module] = {}
    all_histories: Dict[str, Dict[str, List[float]]] = {}
    training_times: Dict[str, float] = {}

    for model_type in model_types:
        t_start = time.time()
        model, history = train_model(model_type, train_loader, val_loader, cfg)
        training_times[model_type] = time.time() - t_start
        all_models[model_type] = model
        all_histories[model_type] = history

    # ---- 3. Test evaluation --------------------------------------------
    all_results: Dict[str, Dict[str, Any]] = {}
    for model_type, model in all_models.items():
        all_results[model_type] = final_evaluation(model, test_loader, model_type, cfg)

    # ---- 4. Visualisations ---------------------------------------------
    logger.info("Generating visualisations …")
    plot_training_curves(all_histories, cfg.output_dir)
    plot_confusion_matrices(all_results, cfg.num_classes, cfg.output_dir)
    plot_metric_comparison(all_results, cfg.output_dir)
    plot_radar_chart(all_results, cfg.output_dir)
    plot_loss_distribution(all_histories, cfg.output_dir)
    plot_per_class_f1(all_results, cfg.num_classes, cfg.output_dir)
    plot_training_time_comparison(training_times, cfg.output_dir)

    # ---- 5. Persist results --------------------------------------------
    save_results_json(all_results, all_histories, cfg.output_dir)

    # ---- 6. Summary table ----------------------------------------------
    print_final_summary(all_results, training_times)

    logger.info("All outputs saved to: %s/", cfg.output_dir)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
