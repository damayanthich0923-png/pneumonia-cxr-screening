# Pneumonia Chest X-ray Screening Prototype (Milestone 3)

A Flask application that serves the ResNet50 pneumonia classifier trained in
`Milestone2_Pneumonia_Model.ipynb`. This is a research prototype and is
not a medical device.

## Project structure

```
milestone3_app/
├── app.py                  Flask routes (/, /predict, /api/predict)
├── inference.py            Loads artefacts, preprocessing, prediction
├── artifacts/              Exported from Colab (dl_artifacts.zip)
│   ├── best_model.pth
│   ├── config.json
│   └── classes.json
├── templates/              index.html, result.html
├── static/style.css
├── colab_parity_cell.py    Paste into the notebook to create parity data
├── tests/                  Automated pytest suite
│   ├── parity_images/      Three images exported from the notebook
│   ├── notebook_reference.json
│   └── unseen_images/      Three or more X-rays from outside both datasets
└── results/                JSON evidence written by the tests
```

## How to run it

```bash
git clone <your-repo-url>
cd milestone3_app
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Unzip `dl_artifacts.zip` and copy `best_model.pth`, `config.json` and
`classes.json` into `artifacts/`. Then start the application:

```bash
python app.py
```

Open http://127.0.0.1:5000 in a browser and upload a PNG or JPEG chest X-ray.

## How to run the tests

```bash
python -m pytest
```

To run one group of tests on its own:

```bash
python -m pytest tests/test_parity.py
python -m pytest tests/test_unseen_inputs.py
python -m pytest tests/test_invalid_inputs.py
python -m pytest tests/test_timing.py
```

Each test writes its evidence to `results/` (parity, unseen inputs, invalid
inputs and CPU timing) as JSON.

## Preparing the parity data

1. Open the Milestone 2 notebook in Colab and run it to the end.
2. Paste the contents of `colab_parity_cell.py` into a new cell and run it.
3. Unzip the downloaded `parity_pack.zip` into `tests/` so that
   `tests/notebook_reference.json` and `tests/parity_images/` exist.

## Decision rule

The model outputs a softmax probability of pneumonia. The label is PNEUMONIA when
that raw probability is at least the threshold in `config.json` (0.1132), which
was chosen on the validation set to favour recall. The confidence shown to the
user is the temperature-scaled probability (T = 1.2367) of the predicted class.
