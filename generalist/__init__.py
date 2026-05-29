"""GENERALIST: an efficient generative model for protein sequence families.

A generative model for categorical data, applied to protein sequence families
(multiple sequence alignments). See the paper:
https://www.biorxiv.org/content/10.1101/2022.12.12.520114v1

Typical usage::

    from generalist import Convert_fastaToNp, Generalist

    data = Convert_fastaToNp("data/msa_BPT1_unimsa.fa")  # one-hot encode an MSA
    model = Generalist(data, k=32)                        # k = latent dimension
    model.train()                                         # fit the model
    generated = model.generate(nGen=1000)                # sample new sequences
"""

__version__ = "1.0.0"

from .generalist_class import Generalist
from .data_process_fns import (
    Convert_fastaToNp,
    Conv_save_NpToFasta,
    Numerify,
    Binarify,
    write_file,
)
from .performance_fns import (
    Calc_nBody_Corr,
    calculate_r_metric,
    calc_r_new,
    calc_ham_arr,
    cal_ham_randompairs,
    calc_weights_potts,
)

__all__ = [
    "Generalist",
    "Convert_fastaToNp",
    "Conv_save_NpToFasta",
    "Numerify",
    "Binarify",
    "write_file",
    "Calc_nBody_Corr",
    "calculate_r_metric",
    "calc_r_new",
    "calc_ham_arr",
    "cal_ham_randompairs",
    "calc_weights_potts",
]
