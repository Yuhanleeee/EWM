# EWM for education

This repository contains the Educational World Model (EWM) experiments for QATD, MOOCCubeX and TalkMoves. Each task trains its own world model. The models share a filtering and transition architecture. The datasets do not share identities or learned parameters.

## Installation

The reference environment uses Python 3.12, PyTorch 2.8.0 with CUDA 12.8 and a single NVIDIA A40. Text training and evaluation use CUDA BF16. CPU execution is available through `--device cpu` for checks. Model training, inference precision and ranking reductions can vary across hardware and software versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The [requirements](requirements.txt) pin the main packages used for the reference run. The tests use small inputs and require no downloads.

## Inputs

Review the original data and model providers' terms before downloading. The package contains code, input manifests and aggregate scores. It excludes raw records, generated dialogue, pretrained weights and trained checkpoints.

```bash
python -m ewm prepare all
```

Replace `all` with `qatd`, `mooccubex` or `talkmoves` for a single experiment. This command downloads missing files using the URLs, model revisions and filenames in [sources.json](ewm/sources.json). Existing files are reused as supplied. The MOOCCubeX file alone is about 3.2 GB. If a source is unavailable, place the corresponding files in this layout and run `python -m ewm prepare all --offline`.

| Source | Local input |
|---|---|
| [QATD](https://github.com/Eedi/qatd-2k-anonymous-clone) | `data/raw/qatd.zip` |
| [MOOCCubeX](https://lfs.aminer.cn/misc/moocdata/data/mooccube2/relations/user-video.json) | `data/raw/mooccubex_user_video.json` |
| [TalkMoves](https://github.com/SumnerLab/TalkMoves) | `data/raw/talkmoves.zip` |
| [T5-small](https://huggingface.co/google-t5/t5-small) | `data/models/t5-small/` |
| [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) | `data/models/distilbert/` |
| [RoBERTa](https://huggingface.co/FacebookAI/roberta-base) | `data/models/roberta-base/` |

Offline preparation checks file availability only. Training and evaluation check the split sizes and the MOOCCubeX catalog size against [splits.json](ewm/splits.json). Changes to file contents, IDs or row order can go undetected when the counts stay the same.

## Train and evaluate

Run each pair independently. Use a fresh checkpoint directory for training.
```bash
python -m ewm train qatd
python -m ewm evaluate qatd
python -m ewm train mooccubex
python -m ewm evaluate mooccubex
python -m ewm train talkmoves
python -m ewm evaluate talkmoves
python -m ewm report --input runs --check results/summary.csv
```

Use `--data` and `--checkpoints` to change the root directories and `--output` to change the evaluation directory. Keep evaluation outputs local. They include per-user ranks and predicted class arrays in dataset order.

The reference scores come from the original EWM runs. Checkpoint replay and training from initialization are separate tests. A fresh training run can differ. The report preserves the measured results and returns a nonzero status if the comparison fails.

## Implementation

- [core.py](ewm/core.py) defines the belief state, masked measurement updates, action-conditioned transitions and auxiliary losses.
- [qatd.py](ewm/qatd.py) trains the state-conditioned T5 generator and computes corpus BLEU and mean ROUGE F1.
- [mooccubex.py](ewm/mooccubex.py) constructs visits, trains the full-catalog model and ranks with the state memory.
- [talk_data.py](ewm/talk_data.py), [talk_training.py](ewm/talk_training.py) and [talkmoves.py](ewm/talkmoves.py) implement transcript alignment, training and classification.
- [report.py](ewm/report.py) validates run identities and aggregates the scores. No reference scores enter model fitting or inference.

The experiments measure text overlap, observed next visits and discourse labels. These measurements do not establish causal learning gains.
