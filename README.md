# Frozen 3D CT Foundation Features for Abdominal Trauma Triage: A Patient-Level Benchmark of Vision-Language and Self-Supervised Models Across 3,147 Patients

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25845754.svg)](https://doi.org/10.5281/zenodo.25845754)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Dr. Godfrey Prince  
**Affiliation:** Department of AI & Analytics, Apollo Hospitals, Chennai, Tamil Nadu 600008, India  
**ORCID:** [0009-0000-0746-7947](https://orcid.org/0009-0000-0746-7947)  
**Preprint (Zenodo):** [10.5281/zenodo.25845754](https://doi.org/10.5281/zenodo.25845754)  
**Contact:** drgodfreyprince_a@apollohospitals.com

## Abstract

A patient-level benchmark of frozen 3D CT foundation-model features for abdominal trauma triage on the RSNA 2023 full cohort (3,147 patients; 4,711 NIfTI CT volumes; 90.09 GiB). Zero-shot Merlin prompting was modest and wording-sensitive (AUROC 0.60-0.70), whereas frozen 2048-D linear probes reached AUROC 0.853 for high-grade solid-organ injury, 0.822 for bowel, 0.808 for spleen and 0.801 for liver, beating CT-FM by +0.07 to +0.21 AUROC across all seven endpoints. A matched 500-patient three-way showdown with Pillar0, Merlin, CT-FM and a 3,712-D fusion probe revealed organ-level complementarity; active extravasation remained the hardest endpoint (full-cohort best AUROC 0.671). The release includes the manuscript, 300 DPI figures, verified evaluation JSONs, reproducible source code, and the locked protocol review.

## Included Release Artifacts

| File | Size |
| --- | ---: |
| `CITATION.cff` | 1,717 B |
| `LICENSE` | 1,071 B |
| `README.md` | 3,174 B |
| `fig4_threeway_pillar0_merlin_ctfm.png` | 1,029,479 B |
| `p4_eval_3way_500.json` | 968,819 B |
| `p4_eval_full.json` | 858,481 B |
| `p4_trauma_ct_dashboard.html` | 186,332 B |
| `paper.pdf` | 1,150,635 B |
| `project_04_trauma_ct.md` | 70,950 B |

## Citation

See [`CITATION.cff`](CITATION.cff) or cite the Zenodo preprint:

> Prince, G. (2026). *Frozen 3D CT Foundation Features for Abdominal Trauma Triage: A Patient-Level Benchmark of Vision-Language and Self-Supervised Models Across 3,147 Patients*. Zenodo. https://doi.org/10.5281/zenodo.25845754

## License

Code and repository release metadata are released under the [MIT License](LICENSE). The preprint manuscript (`paper.pdf`) follows the terms on Zenodo ([https://doi.org/10.5281/zenodo.25845754](https://doi.org/10.5281/zenodo.25845754)).
