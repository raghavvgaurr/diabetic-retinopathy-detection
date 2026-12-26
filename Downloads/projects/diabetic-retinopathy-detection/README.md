# Diabetic Retinopathy Grading

Grades a retina (fundus) photo on the five-step diabetic retinopathy scale, from no disease to proliferative, and shows a heatmap of where the model looked. DenseNet121, PyTorch, Streamlit. Trained on a laptop CPU.

> Student project. Not a medical device, and not for health decisions.

## Results

Measured once on 526 held-out photos, using the model file in this repo.

| Metric | Score |
|---|---|
| Accuracy, 5 grades | 80.4% |
| Quadratic weighted kappa | 0.891 |
| Sensitivity for moderate or worse | 95.1% (195 of 205) |
| Specificity for moderate or worse | 91.9% |

Always answering "No DR" would score 51.3% accuracy, so accuracy alone flatters any model on this data.

![Confusion matrix](results/confusion_matrix.png)

## Where it fails

- **Severe is weak.** It found 9 of the 27 severe photos. Most of the rest were graded moderate or proliferative. There are only 193 severe photos in the whole dataset.
- **It misses some disease.** 10 of the 205 photos that were moderate or worse were graded mild.
- **Low confidence means something.** Below 60% confidence it was right 47% of the time, against 88% above it. That covers 19% of test photos. The app tells the user to treat those as ungraded.
- **One data source.** All photos come from one dataset. It has not been tested on other cameras or hospitals.
- **It always answers.** A photo that is not a retina still gets a grade, and it knows nothing about other eye diseases.

## How it works

1. **Clean the data.** The dataset has 3,662 photos. 128 are exact repeats, which could put the same photo in both training and test. One copy of each is kept, and photos whose copies carry different grades are dropped. 3,504 remain.
2. **Split** 70/15/15, keeping the grade mix the same in each part.
3. **Train.** All layers before the last DenseNet block stay at their ImageNet weights, so their output is computed once and cached. Only the last block and the classifier are trained. That is what makes a CPU enough: about 45 minutes on a 4-core laptop.
4. **Handle rare grades** with a class-weighted loss, and pick the best epoch by validation kappa.
5. **Explain** each prediction with Grad-CAM.

Kappa is used because the grades are ordered: calling a severe eye healthy is a worse mistake than calling it moderate.

## Run it

Needs Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained model (14 MB) is included.

To retrain, download the [dataset from Kaggle](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data), unzip it into `data/`, then:

```
python train.py                  # train, then score
python train.py --evaluate-only  # score the included model
pytest
```

## Files

| File | Purpose |
|---|---|
| `model.py` | Network, preprocessing, Grad-CAM |
| `train.py` | Cleaning, split, training, scoring |
| `app.py` | Streamlit app |
| `test_project.py` | Tests |
| `results/` | Metrics, confusion matrix, list of test photos |

## Data

[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection), resized to 224x224 by Sovit Ranjan Rath.
