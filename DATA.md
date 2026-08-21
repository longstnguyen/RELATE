# Data

The release does not redistribute benchmark corpora, mined bitext, or model
checkpoints. These resources are large and remain governed by their upstream
licenses.

## Upstream collections

- MIRACL topics, qrels, and corpora for Yoruba, Swahili, Indonesian, Thai, and
  Chinese.
- VieQuAD Retrieval for Vietnamese.
- CIRAL test-B for English-to-Yoruba retrieval.
- FLORES-200 development data for parallel adaptation and devtest for
  held-out diagnostics.
- MENYO-20k for Yoruba parallel data.
- OPUS-100 for the matched Vietnamese, Indonesian, Thai, and Chinese parallel
  supplements.
- Glot500 for monolingual adaptation.
- MS MARCO for English retriever training and translated-supervision controls.

Users must review and comply with each dataset's license and access terms.

## Preparation

The basic Yoruba and MIRACL downloads are available through:

~~~bash
python scripts/download_data.py --all
~~~

The locked breadth setup is prepared with:

~~~bash
python scripts/prepare_wsdm_multilang_data.py --help
~~~

Every primary point/RELATE pair must consume identical parallel and
monolingual rows in the same order. FLORES devtest is diagnostic-only and must
not enter training or checkpoint selection.

## Integrity

template/realign-wsdm27/data/dataset_statistics_contract.json records the
expected file hashes and row counts used by the reported evaluation.
template/realign-wsdm27/data/results_snapshot.json records hashes for all
source artifacts consumed by the frozen paper tables. Because raw datasets are
not included here, their hashes can only be rechecked after local preparation.
