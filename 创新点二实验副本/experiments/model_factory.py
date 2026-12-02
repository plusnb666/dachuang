import sys
from pathlib import Path

import torch
from torch import nn


COPY_ROOT = Path(__file__).resolve().parents[1]
INFORMER_ROOT = COPY_ROOT / "实验代码" / "promising_models" / "Informer_model"
for import_path in (str(INFORMER_ROOT), str(COPY_ROOT)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from 实验代码.typical_models import CNN_LSTM_model, CNN_model, GRU_model, LSTM_model
from 实验代码.promising_models.TCN_fc import TCN
from 实验代码.promising_models.my_Transformer import my_Transformer
from 实验代码.promising_models.Informer_model.my_Informer_2 import Informer_2


MODEL_NAMES = (
    "CNN",
    "GRU",
    "LSTM",
    "TCN",
    "Transformer",
    "Informer",
    "CNN-LSTM",
)


def build_model(name, feature_count=4, sequence_length=5):
    if feature_count != 4 or sequence_length != 5:
        raise ValueError("the experiment models require four features and five input hours")
    constructors = {
        "CNN": CNN_model,
        "GRU": lambda: GRU_model(
            feature_num=4, layer_num=1, nodes_num=128, dropout=0
        ),
        "LSTM": lambda: LSTM_model(
            feature_num=4, layer_num=1, nodes_num=128, dropout=0
        ),
        "TCN": lambda: TCN(
            input_size=4,
            tcn_hidden_size=128,
            tcn_n_layers=1,
            tcn_dropout=0,
            out_size=1,
        ),
        "Transformer": lambda: my_Transformer(
            input_size=4,
            trans_hidden_size=128,
            seq_len=5,
            trans_n_heads=4,
            trans_n_layers=1,
            out_size=1,
        ),
        "Informer": lambda: Informer_2(
            enc_in=4,
            d_hidden=32,
            c_out=1,
            seq_len=5,
            label_len=5,
            out_len=1,
            d_model=128,
            n_heads=8,
            e_layers=2,
            d_ff=256,
        ),
        "CNN-LSTM": lambda: CNN_LSTM_model(
            feature_num=4, conv_out=64, hidden_size=128
        ),
    }
    try:
        constructor = constructors[name]
    except KeyError as exc:
        raise ValueError(f"unsupported model: {name}") from exc
    return constructor()


def model_input(name, x, start_hour=0, time_marks=None):
    if x.ndim != 3 or x.shape[1:] != (5, 4):
        raise ValueError("model input must have shape [batch, 5, 4]")
    if name in ("CNN", "CNN-LSTM"):
        return (x.unsqueeze(1),)
    if name != "Informer":
        return (x,)

    if time_marks is not None:
        marks = torch.as_tensor(time_marks, dtype=torch.long, device=x.device)
        if marks.shape != (x.shape[0], x.shape[1], 4):
            raise ValueError("Informer time_marks must have shape [batch, 5, 4]")
        limits = torch.tensor((12, 31, 6, 23), device=x.device)
        if torch.any(marks[..., 0] < 1) or torch.any(marks[..., 0] > limits[0]):
            raise ValueError("Informer month marks must be between 1 and 12")
        if torch.any(marks[..., 1] < 1) or torch.any(marks[..., 1] > limits[1]):
            raise ValueError("Informer day marks must be between 1 and 31")
        if torch.any(marks[..., 2] < 0) or torch.any(marks[..., 2] > limits[2]):
            raise ValueError("Informer weekday marks must be between 0 and 6")
        if torch.any(marks[..., 3] < 0) or torch.any(marks[..., 3] > limits[3]):
            raise ValueError("Informer hour marks must be between 0 and 23")
        return x, marks

    starts = torch.as_tensor(start_hour, dtype=torch.long, device=x.device)
    if starts.ndim == 0:
        starts = starts.expand(x.shape[0])
    if starts.ndim != 1 or starts.shape[0] != x.shape[0] or torch.any(starts < 0):
        raise ValueError("start_hour must be a non-negative scalar or one value per sample")
    hours = starts[:, None] + torch.arange(x.shape[1], device=x.device)[None, :]
    day_index = torch.div(hours, 24, rounding_mode="floor")
    marks = torch.stack(
        (
            torch.remainder(torch.div(day_index, 28, rounding_mode="floor"), 12) + 1,
            torch.remainder(day_index, 28) + 1,
            torch.remainder(day_index, 7),
            torch.remainder(hours, 24),
        ),
        dim=-1,
    )
    return x, marks


def forward_model(model, name, x, start_hour=0, time_marks=None):
    output = model(*model_input(name, x, start_hour, time_marks))
    if not isinstance(output, torch.Tensor):
        raise ValueError(f"{name} must return a tensor")
    if output.ndim == 1:
        output = output.unsqueeze(1)
    if output.ndim != 2 or output.shape != (x.shape[0], 1):
        raise ValueError(f"{name} must return one scalar per sample")
    return output
