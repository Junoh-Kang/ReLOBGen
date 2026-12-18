"""Datasets for core experimental results"""

from pathlib import Path
import random
import sys
from typing import Sequence
import numpy as np
from collections import OrderedDict

# import os
# os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"

import torch

# import torchvision
from torch.utils.data import Dataset, Subset, Sampler
from glob import glob

from relobgen.tokenization.encoding_numpy import (
    Message_Tokenizer,
    Vocab,
    encode_processed_messages,
)
from relobgen.tokenization.message_factorization import (
    field_order,
    model_field_slices,
)
from relobgen.configs.token import TokenConfig
from relobgen.data.selection import select_date_splits
from relobgen.data.book_representation import (
    RAW_L2,
    RAW_L2_WIDTH,
    TICK_GRID_LEVELS,
)
from relobgen.data.processed_messages import (
    resolve_dataset_provenance,
    validate_processed_messages,
)


class LOBSTER_Dataset(Dataset):
    @staticmethod
    def get_masking_fn(
        *, random_msg_idxs=None, random_fields=None, randomize_message=True
    ):
        """Get masking function for given fields
        random_msg_idxs: list of message indices to mask
        random_fields: list of fields to mask.
                       NOTE: either this or random_msg_idxs must be given
        randomize_message: if True, select random message to mask, otherwise
                           mask most recent message
        """
        assert (random_msg_idxs is None) != (random_fields is None)
        selected_fields = tuple(random_fields) if random_fields is not None else None
        selected_positions = (
            tuple(random_msg_idxs) if random_msg_idxs is not None else None
        )

        def masking_fn(
            seq,
            rng,
            *,
            message_factorization,
        ):
            seq = np.array(seq, copy=True)
            if selected_fields is None:
                candidate_positions = selected_positions
            else:
                slices = model_field_slices(message_factorization)
                candidate_positions = [
                    position
                    for field in selected_fields
                    for position in range(slices[field].start, slices[field].stop)
                ]
            if randomize_message:
                m_i = rng.integers(0, seq.shape[0])
            else:
                m_i = seq.shape[0] - 1
            if len(candidate_positions) == 1:
                tok_i = candidate_positions[0]
            else:
                tok_i = rng.choice(candidate_positions)
            y = seq[m_i, tok_i]
            seq[m_i, tok_i] = Vocab.MASK_TOK
            return seq, y

        return masking_fn

    @staticmethod
    def random_mask(
        seq,
        rng,
        exclude_time=True,
        *,
        message_factorization,
    ):
        """Select random token in given seq and set to MSK token
        as prediction target
        """
        # mask a random token in the most recent message
        # and HIDe a random uniform number of other tokens randomly
        seq = np.array(seq, copy=True)

        # select random positions to HIDe
        l = Message_Tokenizer.MSG_LEN

        # exclude time from masking if exclude_time == True
        if exclude_time:
            slices = model_field_slices(message_factorization)
            time_pos = [
                position
                for field in ("time_s", "time_ns")
                for position in range(slices[field].start, slices[field].stop)
            ]
            candidate_pos = [
                position for position in range(l) if position not in time_pos
            ]
            max_hid = len(candidate_pos) + 1
        else:
            candidate_pos = list(range(l))
            max_hid = l + 1

        # sample uniformly without replacement
        hid_pos = sorted(
            rng.choice(
                # list(range(l)),
                candidate_pos,
                rng.integers(1, max_hid),
                replace=False,
            )
        )

        # select one position to MSK from pre-selected HID positions
        msk_pos = rng.choice(hid_pos)
        hid_pos.remove(msk_pos)

        # deterministically hide time if delta_t is not complete (some HID)
        if exclude_time:
            dt_idx = [
                position
                for field in ("delta_t_s", "delta_t_ns")
                for position in range(slices[field].start, slices[field].stop)
            ]
            # part of delta_t is hidden
            if any(i in hid_pos for i in dt_idx):
                # --> also HIDe time
                hid_pos.extend(time_pos)

        y = seq[-1, msk_pos]
        seq[-1, msk_pos] = Vocab.MASK_TOK
        seq[-1, hid_pos] = Vocab.HIDDEN_TOK
        return seq, y

    @staticmethod
    def causal_mask(seq, rng, *, message_factorization):
        """Select random field (e.g price) in most recent message
        for which one token is MSKd (tokens left of MSK are know,
        right of MSK are NA). MSK token becomes prediction target.
        Random subset of other fields are also set to NA.
        This simulates the causal prediction task, where fields
        can be predicted in arbitrary order.
        """
        seq = np.array(seq, copy=True)
        hidden_fields, msk_field = (
            LOBSTER_Dataset._select_sequential_causal_mask_no_time(
                rng,
                message_factorization,
            )
        )

        i_start, i_end = LOBSTER_Dataset._get_tok_slice_i(
            msk_field,
            message_factorization,
        )
        msk_i = rng.integers(i_start, i_end)
        # select random token from last message from selected field
        y = seq[-1][msk_i]
        seq[-1, msk_i] = Vocab.MASK_TOK
        # set tokens after MSK token to HIDDEN for masked field
        if msk_i < (i_end - 1):
            seq[-1, msk_i + 1 : i_end] = Vocab.HIDDEN_TOK
        # set all hidden_fields to HIDDEN
        for f in hidden_fields:
            seq[
                -1,
                slice(
                    *LOBSTER_Dataset._get_tok_slice_i(
                        f,
                        message_factorization,
                    )
                ),
            ] = Vocab.HIDDEN_TOK
        return seq, y

    @staticmethod
    def _select_random_causal_mask(rng):
        """Select random subset of fields and one field to mask"""
        n_fields = len(Message_Tokenizer.FIELDS)
        sel_fields = sorted(
            rng.choice(
                list(range(n_fields)), rng.integers(1, n_fields + 1), replace=False
            )
        )

        msk_field = rng.choice(sel_fields)
        sel_fields = list(set(sel_fields) - {msk_field})
        return sel_fields, msk_field

    @staticmethod
    def _select_unconditional_mask(rng):
        """Select only one field to mask and all other fields to be hidden"""
        n_fields = len(Message_Tokenizer.FIELDS)
        sel_fields = list(range(n_fields))
        msk_field = sel_fields.pop(rng.integers(0, n_fields))
        return sel_fields, msk_field

    @staticmethod
    def _select_sequential_causal_mask(rng):
        """Select tokens random field till end for HID
        preceded by one MSK
        """
        n_fields = len(Message_Tokenizer.FIELDS)
        msk_field = rng.integers(0, n_fields)
        # return tuple(range(msk_field)), msk_field
        return tuple(range(msk_field + 1, n_fields)), msk_field

    @staticmethod
    def _select_sequential_causal_mask_no_time(
        rng,
        message_factorization,
    ):
        """Select tokens from random field to end for HID
        preceded by one MSK
        TIME field is never MSKd (not predicted)
        """
        fields = field_order(message_factorization)
        n_fields = len(fields)
        predictable_fields = [
            i for i, field in enumerate(fields) if field not in {"time_s", "time_ns"}
        ]
        msk_field = rng.choice(predictable_fields)
        # hidden_fields, msk_field
        return tuple(range(msk_field + 1, n_fields)), msk_field

    @staticmethod
    def _get_tok_slice_i(field_i, message_factorization):
        field = field_order(message_factorization)[field_i]
        field_slice = model_field_slices(message_factorization)[field]
        return field_slice.start, field_slice.stop

    def __init__(
        self,
        message_files,
        n_messages,
        mask_fn,
        seed=None,
        n_cache_files=0,
        randomize_offset=True,
        *,
        book_files=None,
        use_simple_book=False,
        book_transform=True,
        book_representation=RAW_L2,
        book_depth=500,
        stored_book_width=None,
        # if given, also load and return raw sequences
        # -> used for inference (not training!)
        return_raw_msgs=False,
        market_start_s=None,
        market_end_s=None,
        max_sequences_per_file=None,
        token_config: TokenConfig,
    ) -> None:

        assert len(message_files) > 0
        assert not (use_simple_book and book_transform)
        if (market_start_s is None) != (market_end_s is None):
            raise ValueError(
                "market_start_s and market_end_s must be provided together"
            )
        if market_start_s is not None and market_start_s >= market_end_s:
            raise ValueError("market_start_s must be smaller than market_end_s")
        if max_sequences_per_file is not None and max_sequences_per_file < 0:
            raise ValueError("max_sequences_per_file must be non-negative")

        self.message_files = message_files  #
        for message_file in self.message_files:
            validate_processed_messages(
                np.load(message_file, mmap_mode="r", allow_pickle=False)
            )
        if book_files is not None:
            assert len(book_files) == len(message_files)
            self.use_book_data = True
            self.book_files = book_files
            self._book_cache = OrderedDict()
        else:
            self.use_book_data = False
        self.use_simple_book = use_simple_book
        self.book_transform = book_transform
        self.book_representation = book_representation
        self.book_depth = book_depth
        self.stored_book_width = stored_book_width
        self.return_raw_msgs = return_raw_msgs
        self.num_days = len(self.message_files)
        self.n_messages = n_messages
        self.market_start_s = market_start_s
        self.market_end_s = market_end_s
        self.max_sequences_per_file = max_sequences_per_file
        if not isinstance(token_config, TokenConfig):
            raise TypeError("token_config must be a TokenConfig")
        self.token_config = token_config
        self.message_factorization = token_config.factorization
        self._use_market_window = market_start_s is not None

        self.n_cache_files = n_cache_files
        self._message_cache = OrderedDict()
        self.vocab = Vocab()
        self.seq_len = self.n_messages * Message_Tokenizer.MSG_LEN
        self.mask_fn = mask_fn
        self.rng = np.random.default_rng(seed)
        self.randomize_offset = randomize_offset
        self._reset_offsets()
        self._set_book_dims()
        self._build_sequence_index()

    def _set_book_dims(self):
        if self.use_book_data:
            observed_widths = set()
            for book_file in self.book_files:
                stored = np.load(book_file, mmap_mode="r", allow_pickle=False)
                if stored.ndim != 2:
                    raise ValueError(
                        f"book arrays must be 2D, got shape {stored.shape} for {book_file}"
                    )
                observed_widths.add(int(stored.shape[1]))
            if len(observed_widths) != 1:
                raise ValueError(
                    "book files have inconsistent stored widths: "
                    f"{sorted(observed_widths)}"
                )
            observed_width = observed_widths.pop()
            self.observed_stored_book_width = observed_width
            if (
                self.stored_book_width is not None
                and observed_width != self.stored_book_width
            ):
                raise ValueError(
                    "stored book width does not match data configuration: "
                    f"configured={self.stored_book_width}, observed={observed_width}"
                )

            if self.book_representation == RAW_L2:
                if self.book_depth != TICK_GRID_LEVELS:
                    raise ValueError(
                        "raw_l2 requires book_depth=500 to preserve the "
                        "fixed model and checkpoint interface"
                    )
                if self.book_transform or self.use_simple_book:
                    raise ValueError(
                        "raw_l2 books must be restored on device, not with "
                        "book_transform or use_simple_book"
                    )
                if observed_width != RAW_L2_WIDTH:
                    raise ValueError(
                        "raw_l2 book arrays must have width "
                        f"{RAW_L2_WIDTH}, got {observed_width}"
                    )
                stored = np.load(self.book_files[0], mmap_mode="r", allow_pickle=False)
                if stored.dtype != np.dtype("int32"):
                    raise ValueError(
                        f"raw_l2 book arrays must use int32, got {stored.dtype}"
                    )
                self.d_book = observed_width
            else:
                raise ValueError(
                    f"book_representation must be raw_l2, got {self.book_representation!r}"
                )
            # TODO: generalize to L3 data
            self.L_book = self.n_messages
        else:
            self.observed_stored_book_width = 0
            self.d_book = 0
            self.L_book = 0

    def _reset_offsets(self):
        """drop a random number of messages from the beggining of every file
        so that sequences don't always contain the same time periods
        """
        if self.randomize_offset:
            self.seq_offsets = {
                i: self.rng.integers(0, self.n_messages)
                for i in range(len(self.message_files))
            }
        else:
            self.seq_offsets = {i: 0 for i in range(len(self.message_files))}

    def _build_sequence_index(self):
        use_explicit_starts = (
            self._use_market_window or self.max_sequences_per_file is not None
        )
        if use_explicit_starts:
            self._seq_starts_by_file = []
            seqs_per_file = []
            for i, file_path in enumerate(self.message_files):
                starts = self._candidate_seq_starts(file_path, self.seq_offsets[i])
                if self._use_market_window:
                    starts = self._filter_market_window_starts(file_path, starts)
                if self.max_sequences_per_file is not None:
                    starts = starts[: self.max_sequences_per_file]
                self._seq_starts_by_file.append(starts)
                seqs_per_file.append(len(starts))
            self._seqs_per_file = np.array(seqs_per_file, dtype=np.int64)
        else:
            self._seq_starts_by_file = None
            self._seqs_per_file = np.array(
                [
                    (self._get_num_rows(f) - self.seq_offsets[i]) // self.n_messages
                    for i, f in enumerate(self.message_files)
                ]
            )

        # store at which observations files start
        self._seqs_cumsum = np.concatenate(([0], np.cumsum(self._seqs_per_file)))
        # count total number of sequences only once
        self._len = int(self._seqs_cumsum[-1])
        if self._len == 0:
            if self._use_market_window:
                raise ValueError(
                    "market-window filter removed all sequences from this split "
                    f"(market_start_s={self.market_start_s}, "
                    f"market_end_s={self.market_end_s}, "
                    f"n_messages={self.n_messages})"
                )
            raise ValueError(
                f"no full sequences available for n_messages={self.n_messages}"
            )

    def _candidate_seq_starts(self, file_path, offset):
        n_rows = self._get_num_rows(file_path)
        n_seqs = max(0, (n_rows - offset) // self.n_messages)
        return offset + np.arange(n_seqs, dtype=np.int64) * self.n_messages

    def _filter_market_window_starts(self, file_path, starts):
        if len(starts) == 0:
            return starts

        messages = np.load(file_path, mmap_mode="r", allow_pickle=True)
        if messages.ndim != 2 or messages.shape[1] <= 8:
            raise ValueError(
                "market-window filtering requires processed message arrays "
                "with time_s in column 8"
            )

        time_s = messages[:, 8]
        window_start = self._searchsorted_sorted_column(
            time_s,
            self.market_start_s,
            side="left",
        )
        window_end = self._searchsorted_sorted_column(
            time_s,
            self.market_end_s,
            side="left",
        )
        last_valid_start = window_end - self.n_messages
        if last_valid_start < window_start:
            return starts[:0]
        return starts[(starts >= window_start) & (starts <= last_valid_start)]

    @staticmethod
    def _searchsorted_sorted_column(values, target, *, side):
        low = 0
        high = len(values)
        if side == "left":
            while low < high:
                mid = (low + high) // 2
                if values[mid] < target:
                    low = mid + 1
                else:
                    high = mid
            return low
        if side == "right":
            while low < high:
                mid = (low + high) // 2
                if values[mid] <= target:
                    low = mid + 1
                else:
                    high = mid
            return low
        raise ValueError("side must be 'left' or 'right'")

    @property
    def shape(self):
        return len(self), Message_Tokenizer.MSG_LEN  # , len(self.vocab)

    def __len__(self):
        return self._len

    def sequence_identity(self, idx):
        """Return the stable source identity for one sequence data point."""
        file_idx, seq_idx = self._get_seq_location(idx)
        sequence_start = self._get_seq_start(file_idx, seq_idx)
        return {
            "dataset_index": int(idx),
            "file": Path(self.message_files[file_idx]).name,
            "sequence_start": int(sequence_start),
            "target_message_index": int(sequence_start + self.n_messages - 1),
        }

    def load_unmasked_sequence(self, idx):
        """Load one encoded sequence before applying the training mask."""
        file_idx, seq_idx = self._get_seq_location(idx)
        messages, book_source = self._get_file_sources(file_idx)

        seq_start = self._get_seq_start(file_idx, seq_idx)
        seq_end = seq_start + self.n_messages
        encoded = encode_processed_messages(
            np.asarray(messages[seq_start:seq_end]),
            self.vocab.ENCODING,
            self.token_config,
        )

        book = None
        if book_source is not None:
            book = book_source[seq_start:seq_end].copy()
            if self.book_transform:
                from relobgen.data.preproc import transform_L2_state

                book = transform_L2_state(book, self.book_depth, 100)
        return encoded, book

    def __getitem__(self, idx):
        if hasattr(idx, "__len__"):
            return list(zip(*self.__getitems__(idx)))

        file_idx, seq_idx = self._get_seq_location(idx)
        messages, book_source = self._get_file_sources(file_idx)
        seq_start = self._get_seq_start(file_idx, seq_idx)
        seq_end = seq_start + self.n_messages
        raw_messages = np.asarray(messages[seq_start:seq_end])
        raw_book = (
            book_source[seq_start:seq_end].copy() if book_source is not None else None
        )
        return self._prepare_sample(raw_messages, raw_book)

    def __getitems__(self, indices):
        """Load one sampler-provided batch without changing its sample order."""
        indices = list(indices)
        if not indices:
            return []

        requests_by_file = {}
        for output_position, idx in enumerate(indices):
            file_idx, seq_idx = self._get_seq_location(idx)
            seq_start = self._get_seq_start(file_idx, seq_idx)
            request = (output_position, seq_start, seq_start + self.n_messages)
            requests_by_file.setdefault(file_idx, []).append(request)

        raw_messages = [None] * len(indices)
        raw_books = [None] * len(indices)
        local_sources = {}
        for file_idx, requests in requests_by_file.items():
            messages, book_source = self._get_file_sources(file_idx, local_sources)
            sorted_requests = sorted(requests, key=lambda request: request[1])
            run = []
            run_start = None
            run_end = None
            for request in sorted_requests:
                _, seq_start, seq_end = request
                if run and seq_start > run_end:
                    self._read_batch_run(
                        run,
                        run_start,
                        run_end,
                        messages,
                        book_source,
                        raw_messages,
                        raw_books,
                    )
                    run = []
                    run_start = None
                    run_end = None
                if not run:
                    run_start = seq_start
                    run_end = seq_end
                else:
                    run_end = max(run_end, seq_end)
                run.append(request)
            if run:
                self._read_batch_run(
                    run,
                    run_start,
                    run_end,
                    messages,
                    book_source,
                    raw_messages,
                    raw_books,
                )

        return [
            self._prepare_sample(message, book)
            for message, book in zip(raw_messages, raw_books)
        ]

    def _read_batch_run(
        self,
        requests,
        run_start,
        run_end,
        messages,
        book_source,
        raw_messages,
        raw_books,
    ):
        message_block = np.asarray(messages[run_start:run_end])
        book_block = (
            np.array(book_source[run_start:run_end], copy=True)
            if book_source is not None
            else None
        )
        for output_position, seq_start, seq_end in requests:
            relative_start = seq_start - run_start
            relative_end = seq_end - run_start
            raw_messages[output_position] = message_block[relative_start:relative_end]
            if book_block is not None:
                raw_books[output_position] = book_block[relative_start:relative_end]

    def _prepare_sample(self, X_raw, book):
        X = encode_processed_messages(
            X_raw,
            self.vocab.ENCODING,
            self.token_config,
        )

        # apply mask and extract prediction target token
        X, y = self.mask_fn(
            X,
            self.rng,
            message_factorization=self.message_factorization,
        )
        X, y = np.asarray(X).reshape(-1), np.asarray(y).reshape(-1)
        # TODO: look into aux_data (could we still use time when available?)

        if book is not None:
            if self.return_raw_msgs:
                book_l2_init = book[0, 1:].copy()

            # tranform from L2 (price volume) representation to fixed volume image
            if self.book_transform:
                from relobgen.data.preproc import transform_L2_state

                book = transform_L2_state(book, self.book_depth, 100)

            # use raw price, volume series, rather than volume image
            # subtract initial price to start all sequences around 0
            if self.use_simple_book:
                # CAVE: first column is Delta mid price
                # p_mid_0 = (book[0, 1] + book[0, 3]) / 2
                # book[:, 1::2] = (book[:, 1::2] - p_mid_0)
                # divide volume by 100
                # book[:, 2::2] = book[:, 2::2] / 100
                pass

            ret_tuple = X, y, book
        else:
            ret_tuple = X, y

        if self.return_raw_msgs:
            if self.use_book_data:
                ret_tuple += (X_raw, book_l2_init)
            else:
                ret_tuple += (X_raw,)

        return ret_tuple

    def _get_file_sources(self, file_idx, local_sources=None):
        if self.n_cache_files == 0:
            if local_sources is not None and file_idx in local_sources:
                return local_sources[file_idx]
            messages = np.load(self.message_files[file_idx], mmap_mode="r")
            book_source = (
                np.load(self.book_files[file_idx], mmap_mode="r")
                if self.use_book_data
                else None
            )
            sources = (messages, book_source)
            if local_sources is not None:
                local_sources[file_idx] = sources
            return sources

        if file_idx not in self._message_cache:
            self._add_to_cache(file_idx)
        return (
            self._message_cache[file_idx],
            self._book_cache[file_idx] if self.use_book_data else None,
        )

    def _add_to_cache(self, file_idx):
        if len(self._message_cache) >= self.n_cache_files:
            # remove item in FIFO order
            _ = self._message_cache.popitem(last=False)
            if self.use_book_data:
                _ = self._book_cache.popitem(last=False)
            del _

        Xm = np.load(self.message_files[file_idx], mmap_mode="r")
        self._message_cache[file_idx] = Xm

        if self.use_book_data:
            Xb = np.load(self.book_files[file_idx], mmap_mode="r")
            self._book_cache[file_idx] = Xb

    def _get_num_rows(self, file_path):
        # only load data header and return length
        d = np.load(file_path, mmap_mode="r", allow_pickle=True)
        return d.shape[0]

    def _get_seq_location(self, idx):
        if idx > len(self) - 1:
            raise IndexError(
                f"index {idx} out of range for dataset length ({len(self)})"
            )
        file_idx = np.searchsorted(self._seqs_cumsum, idx + 1) - 1
        seq_idx = idx - self._seqs_cumsum[file_idx]
        return file_idx, seq_idx

    def _get_seq_start(self, file_idx, seq_idx):
        if self._seq_starts_by_file is None:
            return self.seq_offsets[file_idx] + seq_idx * self.n_messages
        return int(self._seq_starts_by_file[file_idx][seq_idx])


class LOBSTER_Sampler(Sampler):
    def __init__(
        self, dset, n_files_shuffle, batch_size=1, seed=None, shuffle_indices=True
    ):
        self.dset = dset
        assert n_files_shuffle > 0
        self.n_files_shuffle = n_files_shuffle
        self.batch_size = batch_size
        self.shuffle_indices = shuffle_indices

        self.rng = random.Random(seed)

    def reset(self):
        # LOBSTER_Dataset
        if hasattr(self.dset, "num_days"):
            days = range(self.dset.num_days)
        # LOBSTER_Subset
        elif hasattr(self.dset, "indices_on_day"):
            days = list(self.dset.indices_on_day.keys())
        else:
            raise AttributeError(
                "dataset has neither num_days nor indices_on_day attribute."
            )
        # days in random order
        self.days_unused = self.rng.sample(days, len(days))
        self.active_indices = []

    def __iter__(self):
        # reset days and active indices whenever new iterator is created (e.g. new epoch)
        self.reset()

        while len(self.days_unused) > 0 or len(self.active_indices) >= self.batch_size:
            batch = []
            # not enough indices available for full batch
            if len(self.active_indices) < self.batch_size:
                batch += list(self.active_indices)
                # get new indices from new days
                self.active_indices = self._get_new_active_indices(self._get_new_days())
            while len(batch) < self.batch_size:
                # TODO: fix pop from empty list error
                batch.append(self.active_indices.pop())
            if self.batch_size == 1:
                batch = batch[0]
            yield batch

    def _get_new_days(self):
        days = []
        for _ in range(self.n_files_shuffle):
            if len(self.days_unused) > 0:
                days.append(self.days_unused.pop())
            else:
                break
        return days

    def _get_new_active_indices(self, days):
        idx = []
        # LOBSTER_Dataset
        if hasattr(self.dset, "_seqs_cumsum"):
            for d in days:
                idx.extend(
                    list(
                        range(self.dset._seqs_cumsum[d], self.dset._seqs_cumsum[d + 1])
                    )
                )
        elif hasattr(self.dset, "indices_on_day"):
            for d in days:
                idx.extend(self.dset.indices_on_day[d])
        else:
            raise AttributeError(
                "dataset has neither num_days nor indices_on_day attribute."
            )

        if self.shuffle_indices:
            self.rng.shuffle(idx)
        return idx

    def __len__(self):
        return len(self.dset)


class LOBSTER_Subset(Subset):
    def __init__(self, dataset: LOBSTER_Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = sorted(indices)

        self.indices_on_day = self.get_indices_by_day(self.indices)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return self.dataset[[self.indices[i] for i in idx]]
        return self.dataset[self.indices[idx]]

    def get_indices_by_day(self, indices):
        indices_on_day = {}
        day = 0
        i_end = self.dataset._seqs_cumsum[day + 1]

        for i, idx in enumerate(indices):
            while idx >= i_end:
                day += 1
                i_end = self.dataset._seqs_cumsum[day + 1]

            if day not in indices_on_day.keys():
                indices_on_day[day] = []
            indices_on_day[day].append(i)
        return indices_on_day


class LOBSTER:
    _name_ = "lobster"
    l_output = 0

    _collate_arg_names = ["book_data"]  # ['book_data'] #['timesteps']

    def __init__(self, _name_, data_dir=None, **dataset_cfg):
        legacy_split_fields = [
            field for field in ("val_split", "test_split") if field in dataset_cfg
        ]
        if legacy_split_fields:
            raise ValueError(
                "LOBSTER does not support legacy percentage split fields: "
                f"{', '.join(legacy_split_fields)}"
            )
        test_split_fields = [
            field
            for field in ("test_date_from", "test_date_to", "test_days")
            if field in dataset_cfg
        ]
        if test_split_fields:
            raise ValueError(
                "LOBSTER training interface does not accept test split fields: "
                f"{', '.join(test_split_fields)}"
            )
        assert _name_ == self._name_
        self.data_dir = Path(data_dir).absolute() if data_dir is not None else None
        init_args = self.init_defaults.copy()
        init_args.update(dataset_cfg)
        for key, value in init_args.items():
            setattr(self, key, value)
        self.dataset_train = self.dataset_val = self.dataset_test = None

    @classmethod
    def _collate_callback(cls, value, *args, **kwargs):
        return value

    @classmethod
    def _collate(cls, batch, *args, **kwargs):
        elem = batch[0]
        if isinstance(elem, torch.Tensor):
            out = None
            if torch.utils.data.get_worker_info() is not None:
                numel = sum(value.numel() for value in batch)
                storage = elem.storage()._new_shared(numel)
                out = elem.new(storage)
            return cls._collate_callback(
                torch.stack(batch, dim=0, out=out), *args, **kwargs
            )
        if isinstance(elem, np.ndarray):
            return np.stack(batch)
        return np.asarray(batch)

    @classmethod
    def _return_callback(cls, return_value, *args, **kwargs):
        x, y, *z = return_value
        if not z:
            return x, y, {}
        assert len(z) == len(cls._collate_arg_names)
        return x, y, dict(zip(cls._collate_arg_names, z))

    @classmethod
    def _collate_fn(cls, batch, *args, **kwargs):
        """
        Custom collate function.
        Generally accessed by the dataloader() methods to pass into torch DataLoader

        Arguments:
            batch: list of (x, y) pairs
            args, kwargs: extra arguments that get passed into the _collate_callback and _return_callback
        """
        x, y, *z = zip(*batch)

        x = cls._collate(x, *args, **kwargs)
        y = cls._collate(y)
        z = [cls._collate(z_) for z_ in z]

        return_value = (x, y, *z)
        return cls._return_callback(return_value, *args, **kwargs)

    @property
    def init_defaults(self):
        # NOTE: don't add data_dir here, it's added in the base class
        return {
            # "permute": False,
            "train_date_from": None,
            "train_date_to": None,
            "train_days": None,
            "val_date_from": None,
            "val_date_to": None,
            "val_days": None,
            "seed": 42,  # For dataset sampling and offset RNG
            "mask_fn": LOBSTER_Dataset.random_mask,
            "use_book_data": False,
            "use_simple_book": False,
            "book_transform": False,
            "book_representation": RAW_L2,
            "n_cache_files": 0,
            "book_depth": 500,
            "stored_book_width": None,
            "return_raw_msgs": False,
            "market_start_s": None,
            "market_end_s": None,
            "max_sequences_per_file": None,
            "token_config": None,
            "expected_message_preprocessing": None,
        }

    def setup(self):
        self.n_messages = self.msg_seq_len
        message_files = sorted(glob(str(self.data_dir) + "/*message*.npy"))
        assert len(message_files) > 0, f"no message files found in {self.data_dir}"
        if self.use_book_data:
            book_files = sorted(glob(str(self.data_dir) + "/*orderbook_10_proc.npy"))
        else:
            book_files = None

        date_splits = select_date_splits(
            message_files,
            book_files,
            train_date_from=self.train_date_from,
            train_date_to=self.train_date_to,
            train_days=self.train_days,
            val_date_from=self.val_date_from,
            val_date_to=self.val_date_to,
            val_days=self.val_days,
        )
        for split_name in ("train", "val"):
            split = getattr(date_splits, split_name)
            print(
                f"[*] {split_name} split: {len(split.message_paths)} files "
                f"({split.actual_date_from.isoformat()}.."
                f"{split.actual_date_to.isoformat()})"
            )

        self.train_files = date_splits.train.message_paths
        self.val_files = date_splits.val.message_paths
        self.train_book_files = date_splits.train.book_paths
        self.val_book_files = date_splits.val.book_paths
        self.preprocessing_provenance = resolve_dataset_provenance(
            [*self.train_files, *self.val_files]
        )
        if not isinstance(self.token_config, TokenConfig):
            raise TypeError("token_config must be a TokenConfig")
        if (
            self.expected_message_preprocessing
            != self.preprocessing_provenance.message_preprocessing
        ):
            raise ValueError(
                "dataset provenance does not match DataConfig: "
                f"expected message_preprocessing={self.expected_message_preprocessing!r}; "
                "got "
                f"message_preprocessing={self.preprocessing_provenance.message_preprocessing!r}"
            )
        self.message_factorization = self.token_config.factorization

        self.rng = random.Random(self.seed)

        # n_cache_files = 0
        self.dataset_train = LOBSTER_Dataset(
            self.train_files,
            n_messages=self.n_messages,
            mask_fn=self.mask_fn,
            seed=self.rng.randint(0, sys.maxsize),
            n_cache_files=self.n_cache_files,
            randomize_offset=True,
            book_files=self.train_book_files,
            use_simple_book=self.use_simple_book,
            book_transform=self.book_transform,
            book_representation=self.book_representation,
            book_depth=self.book_depth,
            stored_book_width=self.stored_book_width,
            return_raw_msgs=self.return_raw_msgs,
            market_start_s=self.market_start_s,
            market_end_s=self.market_end_s,
            max_sequences_per_file=self.max_sequences_per_file,
            token_config=self.token_config,
        )
        # self.d_input = self.dataset_train.shape[-1]
        self.d_input = len(self.dataset_train.vocab)
        self.d_output = self.d_input
        # sequence length
        self.L = self.n_messages * Message_Tokenizer.MSG_LEN
        # book sequence lengths and dimension (number of levels + 1)
        self.L_book = self.dataset_train.L_book
        self.d_book = self.dataset_train.d_book

        self.dataset_val = None
        if self.val_files:
            self.dataset_val = LOBSTER_Dataset(
                self.val_files,
                n_messages=self.n_messages,
                mask_fn=self.mask_fn,
                seed=self.rng.randint(0, sys.maxsize),
                n_cache_files=self.n_cache_files,
                randomize_offset=False,
                book_files=self.val_book_files,
                use_simple_book=self.use_simple_book,
                book_transform=self.book_transform,
                book_representation=self.book_representation,
                book_depth=self.book_depth,
                stored_book_width=self.stored_book_width,
                return_raw_msgs=self.return_raw_msgs,
                market_start_s=self.market_start_s,
                market_end_s=self.market_end_s,
                max_sequences_per_file=self.max_sequences_per_file,
                token_config=self.token_config,
            )

    def reset_train_offsets(self, seed=None):
        """reset the train dataset to a new random offset
        (e.g. every training epoch)
        keeps the same validation set and removes validation
        indices from training set
        """
        # use a new seed for the train dataset to
        # get a different random offset for each sequence for each epoch
        dataset_seed = self.rng.randint(0, sys.maxsize) if seed is None else int(seed)
        self.dataset_train = LOBSTER_Dataset(
            self.train_files,
            n_messages=self.n_messages,
            mask_fn=self.mask_fn,
            seed=dataset_seed,
            n_cache_files=self.n_cache_files,
            randomize_offset=True,
            book_files=self.train_book_files,
            use_simple_book=self.use_simple_book,
            book_transform=self.book_transform,
            book_representation=self.book_representation,
            book_depth=self.book_depth,
            stored_book_width=self.stored_book_width,
            return_raw_msgs=self.return_raw_msgs,
            market_start_s=self.market_start_s,
            market_end_s=self.market_end_s,
            max_sequences_per_file=self.max_sequences_per_file,
            token_config=self.token_config,
        )

    def __str__(self):
        return f"{'p' if self.permute else 's'}{self._name_}"
