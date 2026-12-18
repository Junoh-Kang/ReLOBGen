from __future__ import annotations
from argparse import Namespace
from functools import partial
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import jax.numpy as np
from jax import random
from flax.training.train_state import TrainState
from jax.scipy.linalg import block_diag
from flax.training import checkpoints
from orbax import checkpoint
from relobgen.models.lob_seq_model import (
    BatchFullLobPredModel,
    BatchLobPredModel,
    FullLobPredModel,
)  # , ParFullLobPredModel

from relobgen.training.train_helpers import create_train_state
from relobgen.models.s5.ssm import init_S5SSM
from relobgen.models.s5.ssm_init import make_DPLR_HiPPO
from relobgen.configs.training import MARKETGPT, TrainConfig


def resolve_checkpoint_seed(args: Namespace | TrainConfig) -> int:
    """Resolve the run seed from a nested config or its runtime adapter."""
    if isinstance(args, TrainConfig):
        return int(args.runtime.run_seed)
    return int(args.run_seed)


def load_train_config_from_checkpoint(
    checkpoint_path: str,
    step: Optional[int] = None,
) -> TrainConfig:
    """Load and validate the nested TrainConfig persisted in a checkpoint."""
    orbax_checkpointer = checkpoint.PyTreeCheckpointer()
    raw_restored = checkpoints.restore_checkpoint(
        checkpoint_path,
        None,
        step=step,
        orbax_checkpointer=orbax_checkpointer,
    )
    if not raw_restored:
        raise FileNotFoundError(f"no checkpoint found under {checkpoint_path}")
    raw_config = raw_restored.get("config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("checkpoint config must be a nested mapping")
    return TrainConfig.from_mapping(_normalize_checkpoint_config(raw_config))


def _normalize_checkpoint_config(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize explicitly supported retired fields in persisted configs only."""
    normalized = dict(raw_config)
    token = normalized.get("token")
    if not isinstance(token, Mapping) or "add_price_ref" not in token:
        return normalized
    if token["add_price_ref"] != "na":
        raise ValueError(
            "unsupported legacy checkpoint token.add_price_ref: "
            f"{token['add_price_ref']!r}"
        )
    normalized["token"] = {
        name: value for name, value in token.items() if name != "add_price_ref"
    }
    return normalized


def runtime_args_from_train_config(config: TrainConfig) -> Namespace:
    """Adapt TrainConfig for the current model initialization boundary."""
    values = {
        **config.data.__dict__,
        **config.token.__dict__,
        **config.model.__dict__,
        **config.training.__dict__,
        **config.runtime.__dict__,
    }
    values.update(
        {
            "message_factorization": config.token.factorization,
            "msg_seq_len": config.model.context_messages,
            "book_depth": config.model.book_grid_levels,
            "stored_book_width": config.data.book_width,
            "book_representation": config.data.book_representation,
            "message_preprocessing": config.data.message_preprocessing,
            "token_config": config.token,
            # Book conversion remains owned by the separate transformation task.
            "book_transform": False,
            "use_simple_book": False,
        }
    )
    if config.model.architecture == MARKETGPT:
        # Shared inference/evaluation call sites thread this S5 flag.
        values["batchnorm"] = False
    return Namespace(**values)


def load_checkpoint(
    state: TrainState,
    path: str,
    config_dict: dict,
    step: Optional[int] = None,
) -> Dict[str, Any]:
    orbax_checkpointer = checkpoint.PyTreeCheckpointer()
    raw_restored = checkpoints.restore_checkpoint(
        path,
        None,
        step=step,
        orbax_checkpointer=orbax_checkpointer,
    )
    if not raw_restored:
        raise FileNotFoundError(f"no checkpoint found under {path}")
    ckpt = dict(raw_restored)
    ckpt["model"] = state
    ckpt.setdefault("config", config_dict)
    restored = checkpoints.restore_checkpoint(
        path, ckpt, step=step, orbax_checkpointer=orbax_checkpointer
    )
    return restored


def init_train_state(
    args: Namespace,
    n_classes: int,
    seq_len: int,
    book_dim: int,
    book_seq_len,
    print_shapes=False,
) -> Tuple[TrainState, Union[partial[BatchLobPredModel], partial[FullLobPredModel]]]:

    in_dim = n_classes

    if args.architecture == MARKETGPT:
        from relobgen.training.marketgpt import init_marketgpt_train_state

        key = random.PRNGKey(getattr(args, "model_seed", resolve_checkpoint_seed(args)))
        init_rng, _train_rng = random.split(key, num=2)
        return init_marketgpt_train_state(args, n_classes=n_classes, rng=init_rng)

    ssm_size = args.ssm_size_base
    ssm_lr = args.ssm_lr_base

    # Set global learning rate lr (e.g. encoders, etc.) as function of ssm_lr
    lr = args.lr_factor * ssm_lr

    # determine the size of initial blocks
    block_size = int(ssm_size / args.blocks)

    run_seed = resolve_checkpoint_seed(args)
    key = random.PRNGKey(getattr(args, "model_seed", run_seed))
    init_rng, train_rng = random.split(key, num=2)

    # Initialize state matrix A using approximation to HiPPO-LegS matrix
    Lambda, _, B, V, B_orig = make_DPLR_HiPPO(block_size)

    if args.conj_sym:
        block_size = block_size // 2
        ssm_size = ssm_size // 2

    Lambda = Lambda[:block_size]
    V = V[:, :block_size]
    Vc = V.conj().T

    # If initializing state matrix A as block-diagonal, put HiPPO approximation
    # on each block
    Lambda = (Lambda * np.ones((args.blocks, block_size))).ravel()
    V = block_diag(*([V] * args.blocks))
    Vinv = block_diag(*([Vc] * args.blocks))

    if print_shapes:
        print("Lambda.shape={}".format(Lambda.shape))
        print("V.shape={}".format(V.shape))
        print("Vinv.shape={}".format(Vinv.shape))
        print("book_seq_len", book_seq_len)
        print("book_dim", book_dim)

    padded = False
    retrieval = False
    ssm_init_fn = init_S5SSM(
        H=args.d_model,
        P=ssm_size,
        Lambda_re_init=Lambda.real,
        Lambda_im_init=Lambda.imag,
        V=V,
        Vinv=Vinv,
        C_init=args.C_init,
        discretization=args.discretization,
        dt_min=args.dt_min,
        dt_max=args.dt_max,
        conj_sym=args.conj_sym,
        clip_eigs=args.clip_eigs,
        bidirectional=args.bidirectional,
    )

    if args.use_book_data:
        # if args.num_devices > 1:
        #     model_cls = ParFullLobPredModel
        # else:
        #     model_cls = BatchFullLobPredModel

        model_cls = partial(
            # projecting sequence lengths down has appeared better than padding
            BatchFullLobPredModel,
            # BatchPaddedLobPredModel,
            # model_cls,
            ssm=ssm_init_fn,
            d_output=n_classes,
            d_model=args.d_model,
            d_book=book_dim,
            n_message_layers=args.n_message_layers,  # 2
            n_fused_layers=args.n_layers,
            n_book_pre_layers=args.n_book_pre_layers,
            n_book_post_layers=args.n_book_post_layers,
            activation=args.activation_fn,
            dropout=args.p_dropout,
            mode=args.mode,
            prenorm=args.prenorm,
            batchnorm=args.batchnorm,
            bn_momentum=args.bn_momentum,
            message_vocab_size=n_classes if args.use_message_token_input else None,
        )
    else:
        if args.num_devices > 1:
            raise NotImplementedError(
                "Message only model not implemented for multi-device training"
            )

        model_cls = partial(
            BatchLobPredModel,
            ssm=ssm_init_fn,
            d_output=n_classes,
            d_model=args.d_model,
            n_layers=args.n_layers,
            padded=padded,
            activation=args.activation_fn,
            dropout=args.p_dropout,
            mode=args.mode,
            prenorm=args.prenorm,
            batchnorm=args.batchnorm,
            bn_momentum=args.bn_momentum,
            message_vocab_size=n_classes if args.use_message_token_input else None,
        )

    # initialize training state
    state = create_train_state(
        model_cls,
        init_rng,
        padded,
        retrieval,
        use_book_data=args.use_book_data,
        in_dim=in_dim,
        book_dim=book_dim,
        book_seq_len=book_seq_len,
        bsz=args.bsz,
        seq_len=seq_len,
        weight_decay=args.weight_decay,
        batchnorm=args.batchnorm,
        opt_config=args.opt_config,
        ssm_lr=ssm_lr,
        lr=lr,
        dt_global=args.dt_global,
        num_devices=args.num_devices,
        use_message_token_input=args.use_message_token_input,
    )

    return state, model_cls
