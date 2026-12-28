# [Educational World Models: A Unified Framework from Observable Behavior to Latent Cognition]()

[Experiments](#experiments) · [Quick start](#quick-start) · [Data](#data) · [Reproducibility](#reproducibility) · [Code guide](#code-guide) · [Citation](#citation)

The **Educational World Model (EWM)** extends world modeling to the internal cognitive world of human learners, providing a unified framework for modeling cognitive dynamics and guiding educational decision-making. EWM bridges observable learning behaviors, latent cognitive states, and educational interventions by modeling how cognition evolves under different instructional actions. This enables educational AI to anticipate the potential consequences of alternative interventions and make informed decisions that balance expected learning gains against instructional costs.

![EWM infers a learner’s cognitive state, forecasts behavior under candidate actions, selects a policy, and updates its belief. Three subfigures show the task-specific models.](assets/EWM-framework.pdf)

## Experiments

We train one EWM per task. The models share an architecture for belief updates and state transitions. We keep learned parameters and learner identities separate across datasets.

| Dataset | Task | Metrics |
| --- | --- | --- |
| **QATD-2k** (`qatd`) | Generate the next tutor response with T5-small conditioned on the problem, dialogue history, and learner state. | Corpus BLEU and mean per-turn ROUGE-2 and ROUGE-L F1 |
| **MOOCCubeX** (`mooccubex`) | Use viewing history and learner state to rank 8,041 candidates for the next visit. Previously watched videos remain eligible. | Recall, NDCG, and MRR at cutoffs 10 and 20 |
| **TalkMoves** (`talkmoves`) | Predict four behavioral indicators from the preceding utterance. Once the student replies, use both utterances to classify the reply into one of five discourse categories. | Accuracy, macro-F1, weighted F1, and macro-F1 by reply length |

<details>
<summary><strong>How EWM learns from behavior</strong></summary>

EWM uses recurrent memory and represents its belief as a diagonal Gaussian. The training objective combines the task loss with two auxiliary losses (Eq. 12).

$$
\mathcal{L} = \mathcal{L}_{\mathrm{task}} + \lambda\left(\mathcal{L}_{\mathrm{obs}} + \mathcal{L}_{\mathrm{chg}}\right).
$$

The auxiliary losses supervise predictions of behavioral indicators and their changes over time. Both use mean squared error over available observations. We set $\lambda = 0.2$ and omit the change loss on TalkMoves because consecutive replies cannot be reliably linked to the same student.

</details>

## Quick start

The reference runs use **Python 3.12**, **PyTorch 2.8.0**, **CUDA 12.8**, and a single **NVIDIA A40**. Text models use BF16 on CUDA for training and evaluation. For small checks, use `--device cpu`.

### 1. Install and run the tests

```bash
git clone https://github.com/Yuhanleeee/EWM.git
cd EWM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

[`requirements.txt`](requirements.txt) pins the main dependencies. The tests use small inputs and require no downloads.

### 2. Prepare the inputs

Review the terms of the [data providers](#data) before downloading. The MOOCCubeX file alone is approximately **3.2 GB**.

```bash
python -m ewm prepare all
```

For one task, replace `all` with `qatd`, `mooccubex`, or `talkmoves`. See [offline preparation](#offline-preparation) if the files are already available locally.

### 3. Train and evaluate

Run any task independently. Use a fresh checkpoint directory for each training run and reuse it for the corresponding evaluation.

```bash
# Tutor response generation
python -m ewm train qatd
python -m ewm evaluate qatd

# Next-video recommendation
python -m ewm train mooccubex
python -m ewm evaluate mooccubex

# Student discourse classification
python -m ewm train talkmoves
python -m ewm evaluate talkmoves
```

Use `--data` for the input root, `--checkpoints` for the checkpoint root, and `--output` for the evaluation directory.


### 4. Compare with the reference runs

After evaluating all three tasks, compare your scores with the [original EWM runs](results/summary.csv).

```bash
python -m ewm report --input runs --check results/summary.csv
```

If you used a custom output directory, set `--input` accordingly. The report validates run identities and aggregates the measured scores. A failed comparison returns a nonzero exit status and preserves your results. Reference scores never enter training or inference.

## Data

The release includes code, input manifests, and aggregate scores. It excludes raw records, generated dialogues, pretrained weights, and trained checkpoints.

The preparation command downloads missing files using the URLs and filenames in [`ewm/sources.json`](ewm/sources.json). It reuses existing files as supplied.

| Provider | Expected local path |
| --- | --- |
| [QATD-2k](https://github.com/Eedi/qatd-2k-anonymous-clone) | `data/raw/qatd.zip` |
| [MOOCCubeX user–video interactions](https://lfs.aminer.cn/misc/moocdata/data/mooccube2/relations/user-video.json) | `data/raw/mooccubex_user_video.json` |
| [TalkMoves](https://github.com/SumnerLab/TalkMoves) | `data/raw/talkmoves.zip` |

### Offline preparation

If a source is unavailable, place the required files at the paths above and run the offline check.

```bash
python -m ewm prepare all --offline
```

Offline preparation checks only that the files are present. Training and evaluation compare split sizes and the MOOCCubeX catalog size with [`ewm/splits.json`](ewm/splits.json). Matching counts do not guarantee identical contents, IDs, or row order.

## Reproducibility

The reference summary records the original EWM runs. 

- **Checkpoint replay** evaluates a saved model with fixed weights.
- **Retraining** starts from initialization, as in the quick start. Hardware and software differences can affect training, inference precision, and numerical reductions during ranking.

### Evaluation protocols

- **QATD-2k.** Of the 4,334 test turns, 1,837 have a reference tutor response ending in a question mark. This subset evaluates how the model phrases a question when one is expected.
- **MOOCCubeX.** The released workflow uses full-catalog cross-entropy. 
- **TalkMoves.** Overall scores cover 7,151 utterance pairs. 

These experiments measure text overlap, next-video ranking, and discourse classification on recorded interactions. They do not establish causal effects of instructional interventions on learning.

## Code guide

| Module | Responsibility |
| --- | --- |
| [`core.py`](ewm/core.py) | Belief representation, masked updates, action-conditioned transitions, and auxiliary losses |
| [`qatd.py`](ewm/qatd.py) | State-conditioned T5 generation and evaluation with BLEU and ROUGE |
| [`mooccubex.py`](ewm/mooccubex.py) | Visit construction, full-catalog training, and ranking with learner memory |
| [`talk_data.py`](ewm/talk_data.py) · [`talk_training.py`](ewm/talk_training.py) · [`talkmoves.py`](ewm/talkmoves.py) | Transcript alignment, model training, and discourse classification |
| [`report.py`](ewm/report.py) | Run validation, score aggregation, and comparison with the reference summary |

## Acknowledgements

We thank the teams behind QATD-2k, MOOCCubeX, and TalkMoves for making their datasets available for research. We also thank the developers of T5, DistilBERT, and RoBERTa for releasing their pretrained models.

## Citation

If you use EWM in your research, please cite our paper.

```bibtex

```
