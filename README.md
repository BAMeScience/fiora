# **FIORA**

Meet FIORA! An in silico fragmentation algorithm designed to predict tandem mass spectra (MS/MS) with high accuracy. Using a graph neural network, FIORA models bond cleavages, fragment intensities, and estimates retention times (RT) and collision cross sections (CCS). Also available on our [online prediction platform](https://apps.bam.de/shn01/fioRa/).

> Nowatzky, Y., Russo, F.F., Lisec, J. et al. FIORA: Local neighborhood-based prediction of compound mass spectra from single fragmentation events. Nat Commun 16, 2298 (2025). https://doi.org/10.1038/s41467-025-57422-4

<br>

<figure>
  <img src="images/graphical_abstract.png" alt="Graphical Abstract" style="width:100%;">
  <figcaption>Fig. 1 | Illustration of the in silico fragmentation workflow (bottom panel) designed to simulate experimental MS/MS fragmentation (top panel).
   The figure is sourced from our publication (referenced above) and is licensed under <a href="http://creativecommons.org/licenses/by/4.0/" target="_blank">CC BY 4.0</a>.</figcaption>
</figure>

<!---
> **Disclaimer: Early Development / Prototype Notice**<br>
> **FIORA** is an algorithm in its early stages of development and is provided as a prototype.
Performance is not guaranteed, functionality may be incomplete, and usability was not a central concern during this phase of development. 
Users should exercise caution.
-->


## Requirements

Developed and tested with the following systems and versions:
* Debian GNU/Linux 11 (bullseye)
* Python 3.10.8
* GCC 11.2.0


## Installation

Installation guide for the FIORA Python package (under 10 minutes):

Clone the project folder 

    git clone https://github.com/BAMeScience/fiora.git

(Optional) Create a new conda environment

    conda create -n fiora python=3.10.8
    conda activate fiora

Change into the project directory (`cd fiora`). Then, install the package (optionally using constraints.txt)

    pip install . -c constraints.txt

(Optional) You may want to test that the package works as intended. This can be done by running the sripts in the *tests* directory or by using pytest (requires: `pip install pytest`)

    pytest -v tests

(Optional) Reproduce complete environment FIORA was developed with:

    pip install -r requirements.txt -c constraints.txt

## Usage

### MS/MS prediction

Use spectral prediction function as follows:

    fiora-predict [-h] -i INPUT -o OUTPUT [--model MODEL] [--rt | --no-rt] [--ccs | --no-ccs] [--annotation | --no-annotation]

An input csv file must be provided and an output file specified (`mgf` or `msp` format).

### Input format

Input files are expected to be in csv format. With a header defining the columns: "Name", "SMILES", "Precursor_type", "CE", "Instrument_type" and rows listing individual queries.
See example [input file](examples/example_input.csv).

### Output format

Predicted spectra are provided in standard `msp` and `mgf` format.

### Ion masses and hydrogen losses

`--ionization` controls how FIORA interprets the five hydrogen-shift channels
on each side of a cleaved bond. It does not change the GNN output dimensions.
Prediction, evaluation and resumed training use the checkpoint setting unless
overridden. Older checkpoints and new training runs default to `legacy`.

| Setting | Behavior |
| --- | --- |
| `legacy` | Reproduce the original mass offsets, annotations and peak matching. |
| `charge` | Use the precursor polarity for fragment masses and annotations. Match only the specified precursor ion to the precursor target. |
| `filtered` | As `charge`, but omit impossible hydrogen losses at export, without redistributing probabilities. Prediction and evaluation only. |
| `masked` | As `charge`, but exclude impossible losses and non-fragmenting edges before softmax and from training targets. The precursor stays available. |

For example, to apply the conservative export filter to the packaged model:

```bash
fiora-predict -i examples/example_input.csv -o examples/example_spec.mgf \
  --annotation --ionization filtered
```

In the corrected modes the SMILES denotes the RDKit reference fragment,
not the rearranged ion. For a singly charged hydrogen ion, the mass is
`RDKit exact mass + delta_H * hydrogen mass + (formal charge - ion charge) * electron mass`.
This avoids counting the charge twice. An annotation such as `[M-3H]-`
requires three removable hydrogens in the reference fragment; deuterium and
tritium do not count. This is a necessary composition check, not a prediction
of chemical stability. The corrected modes require single-bond cleavage
(`--fragmentation-depth 1`, the default) and do not support other adducts or
multiply charged ions.

### Example usage

Run the fiora-predict from within this directory

    fiora-predict -i examples/example_input.csv  -o examples/example_spec.mgf

By default, an open-source model is selected automatically, and predictions typically complete within a few seconds. For faster performance, specify a GPU device using the `--dev` option (e.g., `--dev cuda:0`). The output file (e.g., examples/example_spec.mgf) can be compared with the [expected results](examples/expected_output.mgf) to verify model accuracy. This verification is automatically performed by running pytest (as described above).

### Models and Resources

Default models are packaged under `fiora/resources/models`. The CLI uses these automatically when `--model default` is selected.

Scripts for downloading and preprocessing MSnLib are provided in `resources/data/msnlib` (`download_msnlib.py` and `preprocess_msnlib.py`).

The downloader defaults to MSnLib v7 on Zenodo (`https://zenodo.org/records/16984129`) and accepts both direct file URLs and Zenodo record URLs. For Zenodo record URLs it downloads all files matching `*_ms2.mgf` by default.

```bash
python resources/data/msnlib/download_msnlib.py
python resources/data/msnlib/preprocess_msnlib.py
```

Use `--record-pattern` to select a different subset, e.g. `--record-pattern "*_pos_*.mgf"`.

### MSnLib (Re)training

To (re)train a new FIORA model, use `fiora-train`. For example, to train on MSnLib with the same parameters used for the v1.0 release:

```bash
fiora-train \
  -i resources/data/msnlib/library.csv \
  -o checkpoints/fiora.pt \
  --device cuda:0 \
  --instruments HCD \
  --precursor-modes "[M+H]+,[M-H]-,[M]+,[M]-"
```

The optional `ppm_peak_tolerance` column sets a relative tolerance for matching peaks to fragments. Use a fraction of m/z: `1e-5` means 10 ppm, not `10`. Missing or unreadable values use `--ppm` (default: `1e-4`, or 100 ppm). Before building graphs, `fiora-train` rejects negative values, explicit `NaN` or infinity, and relative tolerances of `0.01` or larger.

The matching window on either side of a peak is `max(m/z * tolerance, 0.01 Da)`. For example, at m/z 200, a requested 10 ppm gives 0.002 Da, so FIORA uses the 0.01 Da minimum (50 ppm). A tolerance of zero uses this minimum at every m/z.

With the default concatenated embeddings, `--embedding-dimension` rounds down separately for the three node features and two edge features. For example, `16` produces 15 node channels and 16 edge channels. With `--residual-connections`, the effective node width must equal `--hidden-dimension`.

To persist per-epoch training history, add `--history-out` (supports `.json` or `.csv`):

```bash
fiora-train ... --history-out checkpoints/fiora_history.json
```

To train with hydrogen constraints, add `--ionization masked` to the training
command and use a separate checkpoint path. The model stores this setting in
its parameters. The MSnLib preprocessing script also accepts `--ionization`
(`legacy`, `charge` or `masked`) for its quality filters. Changing that setting
can change the rows retained. For a controlled comparison, reuse the same CSV,
group split and seed, and check the number of retained training rows.

When a `datasplit` column is present, training uses only the configured training
and validation labels. It never replaces explicit labels with a random split.
Training-only input is allowed; if filtering removes an entire input split,
training stops. Spectra with malformed peaks or no matched intensity are skipped.
Without a split column, the trainer splits by `group_id` when available.
Group IDs may be numbers or strings and must not be missing when grouping is
enabled. Group membership is independent of fragmentation caching: different
atom orderings of the same molecule get separate trees.

New models encode the four MSnLib precursor modes `[M+H]+`, `[M-H]-`, `[M]+`
and `[M]-` by default. Use `--precursor-modes` to specify a different set.
Training, evaluation and prediction reject precursor modes outside the
configured set. Unknown instruments still use the dedicated "other" category.

`--resume checkpoints/fiora.pt` restores the weights, feature layout, category
order, training target and ionization setting. The optimizer and scheduler
start fresh. New checkpoints also store the collision-energy and molecular-weight
normalization limits. For older models trained with nondefault limits, supply
`--ce-upper-limit` and `--weight-upper-limit` when resuming.

`--use-validation-mask` limits the validation loss and metric to valid fragment
channels and the precursor. This is separate from `--ionization masked`, which
also constrains training and prediction.

### Model Evaluation CLI

You can evaluate a trained model on validation/test splits with:

```bash
fiora-eval \
  -i resources/data/msnlib/library.csv \
  -m checkpoints/fiora.pt \
  --device cuda:0 \
  --output-dir checkpoints/eval
```

This prints split-level summary scores (default: `spectral_sqrt_cosine`) and, when available, also reports precursor-excluded metrics (`spectral_sqrt_cosine_wo_prec`, `spectral_sqrt_cosine_avg`). Per-split result files like `validation_eval.csv` and `test_eval.csv` are written when `--output-dir` is set.

If removing the precursor leaves either spectrum without intensity, the
precursor-excluded cosine is zero. Such rows still count toward the mean.
If the peaks column is present, evaluation stops on malformed spectra in the
selected splits instead of silently omitting them from the mean. Without a
peaks column, evaluation runs prediction only.

Compare export settings on the same validation spectra and frozen weights:

```bash
for mode in legacy charge filtered; do
  fiora-eval -i resources/data/msnlib/library.csv \
    -m fiora/resources/models/fiora_OS_v1.0.0.pt \
    --splits validation --ionization "$mode" --output-dir "checkpoints/eval-$mode"
done
```

### Model Info CLI

To inspect key parameters of a trained model checkpoint:

```bash
fiora-model-info -m checkpoints/fiora.pt
```

Use `--as-json` to print the full `model_params` dictionary.

## The Algorithm

FIORA has been developed as a computational tool to predict bond cleavages that occur in the MS/MS fragmentation process and estimate the probabilities of resulting fragment ions. To that end, FIORA utilizes graph neural networks to learn local molecular neighborhoods around bonds, combined with edge prediction to simulate bond dissociation. The prediction determines which fragment (left or right of the bond cleavage, with up to four possible hydrogen losses) retains the charge and which becomes the neutral loss. The figure below illustrates an example fragmentation prediction for a single bond.

<figure>
  <img src="images/fragmentation_algorithm.png" alt="Fragmentation Algorithm" style="width:100%;">
  <figcaption>Fig. 2 | Illustration of FIORA's fragmentation algorithm.  Initially, the local neighborhood (highlighted in blue) of the designated bond is learned through multiple graph convolutions (two shown here). Based on this molecular substructure and bond features, fragment abundances are predicted. In this example, FIORA predicts the loss of two hydrogen atoms, indicating the formation of a new double bond in the right fragment. 
  The figure is sourced from our publication (referenced on top) and is licensed under <a href="http://creativecommons.org/licenses/by/4.0/" target="_blank">CC BY 4.0</a>.</figcaption>
</figure>
