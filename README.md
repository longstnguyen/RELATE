# RELATE

RELATE is a training objective for post-hoc language expansion of a frozen
retriever. Point alignment identifies bilingual sentence pairs, but does not
fully determine the relations among target-language examples. RELATE adds an
off-diagonal Gram-matrix matching term:

$$
\mathcal{L}
= \mathcal{L}_{\mathrm{MLM}}
+ \mathcal{L}_{\mathrm{point}}
+ \lambda_{\mathrm{rel}}
  \left\|\operatorname{offdiag}(H_tH_t^\top)
  -\operatorname{offdiag}(H_eH_e^\top)\right\|_F^2 .
$$

The English route and retrieval model remain frozen. Relative to the matched
point-alignment arm, RELATE adds no trainable parameters and no inference-time
computation.

## What is in this release

- src/xir/: model, training, evaluation, and artifact-writing code.
- scripts/: portable preparation, audit, evaluation, and statistical tests.
- configs/: locked comparison and falsification contracts.
- template/realign-wsdm27/data/results_snapshot.json: machine-readable
  seed-level results, paired inference, controls, and provenance hashes.
- template/realign-wsdm27/data/geometry_diagnostic.json: held-out mechanism
  measurements.
- template/realign-wsdm27/tables/: final tables generated from the snapshot.

The clean release intentionally excludes checkpoints, third-party corpora,
machine-specific launch scripts, SSH credentials, tmux state, and internal
experiment notes.

## Headline evidence and scope

The exact one-factor comparison changes only the relational-loss coefficient.
It covers six languages, two independently trained backbone regimes, eight
language--backbone settings, and three fixed seeds. All 24 predeclared
seed-level directions are positive in the point-alignment family. This is not a
claim that RELATE is a universal add-on: compatibility gains shrink under rank
distillation and can reverse for explicit-negative objectives. The snapshot
retains both the positive primary evidence and these boundary results.

## Installation

Python 3.10 or newer is required. A CUDA-enabled PyTorch build is needed for
training and retrieval evaluation.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
~~~

## Verify the released numbers

~~~bash
python scripts/verify_public_artifact.py
PYTHONPATH=src python scripts/test_relational_falsification.py
PYTHONPATH=src python scripts/test_relational_scale_control.py
PYTHONPATH=src python scripts/test_published_objectives.py
~~~

The verifier is offline: it checks the frozen snapshot, completeness counts,
seed directions, and the generated table inventory without downloading models
or benchmark corpora.

## Data preparation

Raw benchmark and training data are not redistributed. See
[DATA.md](DATA.md) for upstream sources and preparation commands. The locked
dataset statistics and hashes are retained in
template/realign-wsdm27/data/dataset_statistics_contract.json.

## Minimal training intervention

For the X-MOD route, the matched arms differ only in --rel-weight:

~~~bash
# Point-alignment control
python -m xir.training.train_lang_module \
  --mode align --rel-weight 0 --out runs/point

# Point alignment + RELATE
python -m xir.training.train_lang_module \
  --mode align --rel-weight 1 --out runs/relate
~~~

All other arguments, data order, initialization, budget, and checkpoint rule
must remain identical. The locked multi-language and published-objective
contracts in configs/ record the full experiment design.

## Paper and supplementary material

- Paper: Long S. T. Nguyen, Cong-Duy Nguyen, Anh Tuan Luu, Vu N. Duong, and
  Tho T. Quan. *Sentence Matching Is Not Enough: Relational Geometry Transfer
  for Post-Hoc Language Expansion of Retrievers.* WSDM '27.
  https://doi.org/10.1145/3862322.3863660
- Supplementary material (per-seed effects, perplexity control, provenance,
  mechanism controls, and post hoc analyses):
  [paper/RELATE_WSDM27_supplement.pdf](paper/RELATE_WSDM27_supplement.pdf)

## Over-dispersion diagnostic

Before adding RELATE to a new route, check whether point alignment has left the
target batch far from the teacher's angular scale. The check needs no relevance
judgments and works with any encoder: embed the same held-out parallel
sentences with the frozen source route and with the new target route, save
both as `[N, D]` `.npy` arrays (row i of each file is the same pair), and run

~~~bash
python scripts/check_route_scale.py --teacher en.npy --target tgt.npy --block 64
~~~

A strongly negative `scale_gap` together with high `acc@1` is the
over-dispersion pattern that RELATE corrects. Low relational error with
near-chance `acc@1` indicates collapse, not transfer.

## Post hoc analyses

The supplementary Section S7 reports analyses run after the main experiments:
mechanism controls on three languages (including a two-moment target),
relational-weight sensitivity, smaller bitext subsets, reproduction on a single
GPU type, and training cost. Their summary statistics are in
template/realign-wsdm27/data/camera_ready_results.json; the job list is
configs/camera_ready_jobs.tsv and the trainer is
src/xir/training/train_adapter_on_retriever_camera.py. The interleaved cost
benchmark is scripts/bench_relate_overhead.py.

## Citation

~~~bibtex
@inproceedings{nguyen2027relate,
  author    = {Nguyen, Long S. T. and Nguyen, Cong-Duy and Luu, Anh Tuan and
               Duong, Vu N. and Quan, Tho T.},
  title     = {Sentence Matching Is Not Enough: Relational Geometry Transfer
               for Post-Hoc Language Expansion of Retrievers},
  booktitle = {Proceedings of the Twentieth ACM International Conference on
               Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  doi       = {10.1145/3862322.3863660}
}
~~~
