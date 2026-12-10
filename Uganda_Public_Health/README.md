# Uganda Public Health Data Science Project (DSC8203)

## Quick start in VS Code
1. Extract this project folder.
2. Open the folder (not just the notebook) in VS Code.
3. Create a virtual environment in the VS Code terminal:
   - Windows: `py -m venv .venv`
   - PowerShell: `.venv\\Scripts\\Activate.ps1`
4. Install packages: `python -m pip install -r requirements.txt`
5. In VS Code, install/enable the Python and Jupyter extensions and select `.venv` as the notebook kernel.
6. Run `python download_uganda.py` from the project root.
7. Open `notebooks/Uganda_Public_Health_Analysis.ipynb` and use **Run All**.
8. In the notebook, inspect the real PMA columns and codebook, then set the target, predictors, and positive/negative class values. Do not guess codes.
9. Replace `ACCESS_NO_1` and `ACCESS_NO_2` with the two group members' access numbers before saving assignment-named files.

## Data acquisition
`download_uganda.py` downloads PMA Uganda 2022 data (Dataverse file ID 13716) and searches Europe PMC for at least 300 unique Uganda-related open-access reproductive-health abstracts. It stops rather than fabricating records if either threshold is not met.

## Important methodological notes
- Confirm PMA's dataset documentation, questionnaire, codebook, licence, survey weights, strata and clusters.
- A survey's row count must meet the assignment requirement; the script checks >=4,000 rows and >=8 columns.
- Abstracts are not full-text articles and are not sentiment-labelled. The notebook uses TF-IDF and K-means topic clustering.
- The survey and abstracts have different units of analysis. The notebook proposes indirect contextual integration, not a false respondent-level merge.
- The notebook includes reusable analysis scaffolding. It cannot honestly generate final findings until you inspect the downloaded variable definitions and choose a valid outcome.
- Do not publish confidential or personally identifiable data or redistribute source content contrary to its licence.

## Expected structure
- `download_uganda.py`: reproducible data acquisition
- `data/`: downloaded and processed datasets
- `notebooks/`: analysis notebook
- `models/`: saved model artifacts
- `reports/figures/`: plots and evaluation tables
- `app.py`: Streamlit prototype (to be configured after model training)
