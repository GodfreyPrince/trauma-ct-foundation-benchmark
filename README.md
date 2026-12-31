# Frozen 3D CT Foundation Features for Abdominal Trauma Triage: A Patient-Level Benchmark of Vision-Language and Self-Supervised Models Across 3,147 Patients

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25845754.svg)](https://doi.org/10.5281/zenodo.25845754)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--0746--7947-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-0746-7947)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Preprint: CC-BY-4.0](https://img.shields.io/badge/Preprint-CC--BY--4.0-lightgrey.svg)](https://zenodo.org/records/25845754)

**Author:** Godfrey Prince (Independent Researcher · [ORCID: 0009-0000-0746-7947](https://orcid.org/0009-0000-0746-7947))  
**Preprint (Zenodo):** [10.5281/zenodo.25845754](https://zenodo.org/records/25845754)  
**Release Date:** 2026-12-31 · **Version:** 1.0.0

## Abstract

A patient-level benchmark of frozen 3D CT foundation-model features for abdominal trauma triage on the RSNA 2023 full cohort (3,147 patients; 4,711 NIfTI CT volumes; 90.09 GiB). Zero-shot Merlin prompting was modest and wording-sensitive (AUROC 0.60-0.70), whereas frozen 2048-D linear probes reached AUROC 0.853 for high-grade solid-organ injury, 0.822 for bowel, 0.808 for spleen and 0.801 for liver, beating CT-FM by +0.07 to +0.21 AUROC across all seven endpoints. A matched 500-patient three-way showdown with Pillar0, Merlin, CT-FM and a 3,712-D fusion probe revealed organ-level complementarity; active extravasation remained the hardest endpoint (full-cohort best AUROC 0.671). The release includes the manuscript, 300 DPI figures, verified evaluation JSONs, reproducible source code, and the locked protocol review.

## Keywords

`abdominal trauma CT`, `3D CT`, `foundation models`, `vision-language models`, `Merlin`, `Pillar0`, `CT-FM`, `frozen linear probes`, `few-shot learning`, `triage`, `RSNA 2023`, `clinical AI`

## Preprint & Artifacts

- **Full Manuscript PDF:** Available on Zenodo at [https://zenodo.org/records/25845754](https://zenodo.org/records/25845754)
- **Code Repository:** [https://github.com/GodfreyPrince/trauma-ct-foundation-benchmark](https://github.com/GodfreyPrince/trauma-ct-foundation-benchmark)

> Note: Code and reproducibility scripts in this repository are being staged alongside the Zenodo preprint release. Third-party clinical datasets and model weights are not redistributed.

## Citation

```bibtex
@article{prince_2026_25845754,
  author  = {Prince, Godfrey},
  title   = {Frozen 3D CT Foundation Features for Abdominal Trauma Triage: A Patient-Level Benchmark of Vision-Language and Self-Supervised Models Across 3,147 Patients},
  year    = {2026},
  month   = {12},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25845754},
  url     = {https://doi.org/10.5281/zenodo.25845754},
  keywords = {abdominal trauma CT, 3D CT, foundation models, vision-language models, Merlin, Pillar0, CT-FM, frozen linear probes, few-shot learning, triage, RSNA 2023, clinical AI},
  note    = {Preprint}
}
```

## License

- **Code:** [MIT License](LICENSE)
- **Manuscript & Figures:** Creative Commons Attribution 4.0 International (CC-BY-4.0)
