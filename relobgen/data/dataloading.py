import time
from dataclasses import dataclass
from typing import Optional, TypeVar

import torch
from torch.utils.data import Sampler

from relobgen.data.lobster_dataset import LOBSTER, LOBSTER_Dataset, LOBSTER_Sampler
from relobgen.configs.data import DataConfig
from relobgen.configs.token import TokenConfig


DataLoader = TypeVar("DataLoader")


def make_data_loader(
    dset,
    dobj,
    seed: int,
    batch_size: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    collate_fn: callable = None,
    sampler: Optional[Sampler] = None,
    num_workers: int = 0,
):
    """Create a seeded Torch DataLoader using the original LOBS5/S5 behavior."""
    if seed is not None:
        rng = torch.Generator()
        rng.manual_seed(seed)
    else:
        rng = None

    if dobj is not None:
        assert collate_fn is None
        collate_fn = dobj._collate_fn

    if sampler is not None:
        shuffle = False

    return torch.utils.data.DataLoader(
        dataset=dset,
        collate_fn=collate_fn,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=rng,
        sampler=sampler,
        num_workers=num_workers,
    )


@dataclass(frozen=True)
class PredictionDatasetBundle:
    dataset: LOBSTER
    train_loader: DataLoader
    validation_loader: DataLoader | None
    message_input_dim: int
    message_output_dim: int
    message_sequence_length: int
    book_sequence_length: int
    observed_book_width: int
    train_size: int


ReturnType = PredictionDatasetBundle


def create_lobster_prediction_dataset(
    data_config: DataConfig,
    token_config: TokenConfig,
    *,
    seed: int = 42,
    mask_fn=LOBSTER_Dataset.causal_mask,
    msg_seq_len: int = 500,
    bsz: int = 128,
    use_book_data: bool = False,
    n_data_workers: int = 0,
    n_cache_files: Optional[int] = None,
    n_files_shuffle: Optional[int] = None,
    return_raw_msgs: bool = False,
) -> ReturnType:
    """ """

    n_cache_files = 10_000_000 if n_cache_files is None else n_cache_files
    n_files_shuffle = 0 if n_files_shuffle is None else n_files_shuffle
    print("[*] Generating LOBSTER Prediction Dataset from", data_config.dir_name)
    name = "lobster"

    dataset_obj = LOBSTER(
        name,
        data_dir=data_config.dir_name,
        mask_fn=mask_fn,
        msg_seq_len=msg_seq_len,
        use_book_data=use_book_data,
        book_representation=data_config.book_representation,
        stored_book_width=data_config.book_width,
        n_cache_files=n_cache_files,
        seed=seed,
        train_date_from=data_config.train_date_from,
        train_date_to=data_config.train_date_to,
        train_days=data_config.train_days,
        val_date_from=data_config.val_date_from,
        val_date_to=data_config.val_date_to,
        val_days=data_config.val_days,
        market_start_s=data_config.market_start_s,
        market_end_s=data_config.market_end_s,
        max_sequences_per_file=data_config.max_sequences_per_file,
        return_raw_msgs=return_raw_msgs,
        token_config=token_config,
        expected_message_preprocessing=data_config.message_preprocessing,
    )
    setup_start = time.monotonic()
    print("[*] Setting up LOBSTER sequence index...", flush=True)
    dataset_obj.setup()
    print(
        f"[*] LOBSTER sequence index ready in {time.monotonic() - setup_start:.2f}s",
        flush=True,
    )

    print("Using mask function:", mask_fn)

    # use sampler to only get individual samples and automatic batching from dataloader
    # trn_sampler = LOBSTER_Sampler(
    # dataset_obj.dataset_train, n_files_shuffle=5, batch_size=1, seed=seed)

    trn_loader = create_lobster_train_loader(
        dataset_obj,
        seed,
        bsz,
        n_data_workers,
        reset_train_offsets=False,
        n_files_shuffle=n_files_shuffle,
    )
    # NOTE: drop_last=True recompiles the model for a smaller batch size
    val_loader = None
    if dataset_obj.dataset_val is not None:
        val_loader = make_data_loader(
            dataset_obj.dataset_val,
            dataset_obj,
            seed=seed,
            batch_size=bsz,
            drop_last=True,
            shuffle=False,
            num_workers=n_data_workers,
        )
    N_CLASSES = dataset_obj.d_output
    SEQ_LENGTH = dataset_obj.L
    IN_DIM = dataset_obj.d_input
    TRAIN_SIZE = len(dataset_obj.dataset_train)
    BOOK_SEQ_LEN = dataset_obj.L_book
    return PredictionDatasetBundle(
        dataset_obj,
        trn_loader,
        val_loader,
        IN_DIM,
        N_CLASSES,
        SEQ_LENGTH,
        BOOK_SEQ_LEN,
        getattr(dataset_obj.dataset_train, "observed_stored_book_width", 0),
        TRAIN_SIZE,
    )


def create_lobster_train_loader(
    dataset_obj,
    seed,
    bsz,
    num_workers,
    reset_train_offsets=False,
    n_files_shuffle=0,
):
    if reset_train_offsets:
        dataset_obj.reset_train_offsets(seed=seed)
    if n_files_shuffle and n_files_shuffle > 0:
        trn_sampler = LOBSTER_Sampler(
            dataset_obj.dataset_train,
            n_files_shuffle=n_files_shuffle,
            batch_size=1,
            seed=seed,
            shuffle_indices=False,
        )
    else:
        trn_sampler = None
    trn_loader = make_data_loader(
        dataset_obj.dataset_train,
        dataset_obj,
        seed=seed,
        batch_size=bsz,
        shuffle=trn_sampler is None,
        sampler=trn_sampler,
        num_workers=num_workers,
    )
    return trn_loader


Datasets = {
    # financial data
    "lobster-prediction": create_lobster_prediction_dataset,
}
