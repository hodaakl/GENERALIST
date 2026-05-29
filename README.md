# GENERALIST

**An efficient generative model for protein sequence families.**

[![Paper](https://img.shields.io/badge/bioRxiv-10.1101%2F2022.12.12.520114-b31b1b)](https://www.biorxiv.org/content/10.1101/2022.12.12.520114v1)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

GENERALIST is a generative model for categorical data. We apply it to protein
sequence families — multiple sequence alignments (MSAs), with 21 categories
(20 amino acids + gap) — to learn the distribution of a family and generate new,
realistic sequences. It also generalizes to any categorical dataset.

> Akl, Emison, Zhao, Mondal, Perez, Dixit.
> *GENERALIST: An efficient generative model for protein sequence families.*
> bioRxiv 2022.12.12.520114. https://doi.org/10.1101/2022.12.12.520114

---

## Installation

GENERALIST is a small Python package with two dependencies (`numpy`, `torch`).
We recommend installing it into a virtual environment:

```bash
# 1. Clone the repository
git clone https://github.com/hodaakl/GENERALIST
cd GENERALIST

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the package (editable install)
pip install -e .
```

That's it — you can now `import generalist` from anywhere while the environment
is active. To leave the environment later, run `deactivate`.

> **Reproducing the exact paper environment?** The versions used in the paper are
> pinned in [`requirements.txt`](requirements.txt) (`numpy==1.20.3`,
> `torch==1.11.0`). Install them with `pip install -r requirements.txt` before
> `pip install -e .` if you need that exact setup.

---

## Quickstart

```python
from generalist import Convert_fastaToNp, Generalist

# 1. One-hot encode a multiple sequence alignment (fasta) into a
#    (n_categories, n_sequences, n_positions) tensor.
data = Convert_fastaToNp("data/msa_BPT1_unimsa.fa", binary=True, labels_inc=True)

# 2. Build the model. k is the latent dimension (chosen by you).
model = Generalist(data, k=32)

# 3. Fit. Training runs on GPU automatically if one is available.
model.train()

# 4. Generate new sequences (numerical encoding, shape: (nGen, n_positions)).
generated = model.generate(nGen=1000)
print(generated.shape)
```

To save generated sequences back to a fasta file:

```python
from generalist import Conv_save_NpToFasta

Conv_save_NpToFasta(generated, path="generated.fa", label="generated_seq", save=True)
```

A ready-to-run version of this pipeline lives in [`main.py`](main.py):

```bash
python main.py
```

### Input format

Fasta files should use **uppercase** amino-acid letters with **`-`** as the gap
symbol (not `.`). Five example alignments are provided in [`data/`](data).

---

## Tutorial

For a guided walkthrough — running inference, generating sequences, and assessing
quality with statistical (n-body correlation, r-metric) and Hamming-distance
tests — see the Jupyter notebook:

```bash
jupyter notebook jupyter/generalist_tutorial.ipynb
```

---

## Public API

Everything below is importable directly from `generalist`:

| Object | Purpose |
| --- | --- |
| `Generalist` | The model: `.train()` to fit, `.generate()` to sample. |
| `Convert_fastaToNp` | Encode a fasta MSA into a one-hot (or numerical) array. |
| `Conv_save_NpToFasta` | Write numerical/one-hot sequences back to a fasta file. |
| `Numerify` / `Binarify` | Convert between one-hot and integer encodings. |
| `Calc_nBody_Corr`, `calculate_r_metric`, `calc_r_new` | Statistical quality metrics. |
| `calc_ham_arr`, `cal_ham_randompairs` | Hamming-distance analyses. |
| `calc_weights_potts` | Sequence reweighting used in DCA comparisons. |

---

## Repository layout

| Path | Contents |
| --- | --- |
| `generalist/` | The package source: model, inference, data processing, performance metrics. |
| `data/` | Example multiple sequence alignments (fasta). |
| `jupyter/` | The tutorial notebook. |
| `main.py` | Minimal end-to-end example script. |
| `benchmark/` | Implementations used to compare against other models (adabmDCA, ArDCA, VAE). |
| `previous_versions/` | Earlier versions of the code, kept for reference. |
| `todo.txt` | Running list of ideas and to-do items. |

---

## License

The **code** in this repository is released under the
[Apache License 2.0](LICENSE).

The associated bioRxiv preprint (the manuscript) is made available by the
author/funder under a
[CC-BY-NC-ND 4.0 International license](https://creativecommons.org/licenses/by-nc-nd/4.0/).

---

## Contact

University of Florida — Physics Department, Laboratory of Computational Biophysics (2022)

For questions or feedback:

- Hoda Akl — hodaakl@gmail.com
- Brooke Emison — bemison@ufl.edu
- Purushottam Dixit — pdixit@ufl.edu
