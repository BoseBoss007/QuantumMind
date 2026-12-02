# Raw data sources (NOT redistributed here)

Only *derived feature tables* are in `data/processed/`. Raw recordings must be obtained from the original owners.

| Dataset | What we used | Where to get it | Access terms |
|---|---|---|---|
| WESAD | Empatica E4 wrist CSVs (`S*_E4_Data`) + `S*_quest.csv` for 14 subjects (S2-S17; S1, S5, S12 not used) | Schmidt et al., ICMI 2018 (UCI ML repository) | Research use; cite the paper |
| AMIGOS | `Data_Preprocessed_P{01,07,08,12-15,22-25,28,36,37,40}.mat` | Miranda-Correa et al., IEEE TAC 2021 | Requires signing the dataset EULA |
| StudentLife | Behavioural sensing + PHQ-9/PSS (49 students, 46 with PHQ-9) | Wang et al., UbiComp 2014 (Dartmouth) | Public, cite the paper |
| GAD-7 survey | 24,292 item-level responses with response times (`6_GAD7_anxiety_survey.csv`) | Public item-response corpus (original source/licence: **add yours here**) | Check source licence |

## Before you make this repository public
* WESAD and AMIGOS tables contain per-window / per-trial features **derived from** licensed data. Check each dataset's terms
  (AMIGOS in particular) permit redistributing derived features; if unsure, keep the repo **private** or delete those CSVs and
  re-generate them with `src/feature_engineering/`.
* The GAD-7 file's original source and licence are not recorded in this repo -- add them above.

## Regenerating the feature tables from raw data
```bash
python -m src.feature_engineering.extract_wesad  --raw_dir <WESAD_E4_root>  --out_dir data/processed
python -m src.feature_engineering.extract_amigos --mat_dir <AMIGOS_mat_dir> --out_dir data/processed
```
(StudentLife and GAD-7 tables were prepared from the original CSV exports; see `docs/DATA_CARD.md`.)
