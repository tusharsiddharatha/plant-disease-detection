# 🌿 Plant Disease Detection System

An AI-powered computer vision app that looks at a photo of a plant leaf and tells you
whether it's healthy or, if not, which disease it most likely has - along with basic
symptoms and treatment advice. Built as part of an AI & Machine Learning internship
project (Task 3: Plant Disease Detection System).

This isn't just the bare minimum - on top of the required CNN + prediction dashboard,
it also includes:

- A confidence breakdown chart (not just the top guess)
- A small built-in disease knowledge base (symptoms + treatment suggestions)
- Batch upload mode (check several leaves in one go)
- A downloadable CSV of everything you've checked in the current session
- Training curves + a confusion matrix auto-generated after training, so you can
  actually see how good the model is instead of just trusting a number

---

## How it works (short version)

1. A Convolutional Neural Network (CNN) is trained on labeled leaf images (healthy vs.
   various diseases, per crop).
2. The trained model is saved to `model/plant_disease_model.h5`.
3. A Streamlit app (`app.py`) loads that model and lets you upload a photo, runs it
   through the model, and shows the prediction + advice.

---

## Project structure

```
plant-disease-detection/
├── app.py                  # Streamlit dashboard (the "product")
├── train_model.py          # Training script - run this first
├── model.py                # CNN architecture definition
├── predict.py               # Prediction helper (used by app.py + CLI)
├── disease_info.py         # Local knowledge base: symptoms & treatment text
├── requirements.txt
├── .gitignore
├── LICENSE
├── README.md
├── dataset/                 # NOT included - you download this, see below
└── model/                   # Created automatically after training
    ├── plant_disease_model.h5
    ├── class_names.json
    ├── training_history.png
    └── confusion_matrix.png
```

---

## Dataset

This project is built around the **PlantVillage dataset**, one of the most widely used
open datasets for plant leaf disease classification (~54,000 images across 38
classes covering 14 crop species).

- GitHub source: **https://github.com/spMohanty/PlantVillage-Dataset**
- It's also mirrored on Kaggle if you prefer a zip download:
  https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

The dataset itself is **not included in this repo** (it's a few GB and isn't mine to
redistribute) - you'll download it once, locally.

### Expected folder layout

The training script uses Keras' `ImageDataGenerator.flow_from_directory`, which expects
**one sub-folder per class**, like this:

```
dataset/
├── Tomato___Late_blight/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Tomato___healthy/
│   └── ...
├── Potato___Early_blight/
│   └── ...
└── ...
```

The PlantVillage GitHub repo's `raw/color` folder is already organized exactly this
way, so you can mostly just download and point `train_model.py` at it.

If you want a smaller, faster-to-train subset for a class demo, just pick 4-6 of the
folders (e.g. only the Tomato and Potato classes) and copy them into your own
`dataset/` folder - the code doesn't care how many classes there are, it reads
whatever folders it finds.

---

## Setting this up on your PC (VS Code)

### 1. Prerequisites

- Python 3.10 or 3.11 (TensorFlow doesn't yet support the very latest Python versions
  reliably - 3.10/3.11 is the safe choice)
- VS Code with the Python extension installed
- ~5 GB free disk space (dataset + TensorFlow)

### 2. Get the project into VS Code

Unzip the project folder anywhere, then in VS Code: **File → Open Folder** → select
`plant-disease-detection`.

### 3. Create a virtual environment

Open the VS Code terminal (`` Ctrl + ` ``) and run:

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Windows (cmd):** `venv\Scripts\activate.bat`
- **macOS / Linux:** `source venv/bin/activate`

VS Code should also prompt you to select this new environment as the workspace
interpreter - click "Yes"/select it (bottom right corner shows the active interpreter).

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs TensorFlow, Streamlit, and the other libraries used in the project.

### 5. Download the dataset (for training only)

If you want to retrain the model, the full PlantVillage dataset is still required. Use `prepare_dataset.py` to link or copy the folders into `dataset/` without adding gigabytes of raw images to this repo.

```bash
git clone https://github.com/spMohanty/PlantVillage-Dataset.git
python prepare_dataset.py --source "PlantVillage-Dataset/raw/color" --mode junction
```

If you do not want to train locally and only want to deploy the app, skip to the next section.

### 6. Push the model artifacts or use remote download

Streamlit needs the trained model weights and the class index file to run the app.

Option 1: commit and push `model/plant_disease_model.h5` and `model/class_names.json`
- If `plant_disease_model.h5` is large, track it with Git LFS using `.gitattributes`.

Option 2: use remote downloads from Streamlit secrets
- Add `MODEL_URL` and `CLASS_NAMES_URL` to Streamlit secrets or app settings.
- The app will download the files when it first starts.

Example `.streamlit/secrets.toml`:

```toml
MODEL_URL = "https://example.com/plant_disease_model.h5"
CLASS_NAMES_URL = "https://example.com/class_names.json"
```

### 6. Train the model

```bash
python train_model.py --data_dir dataset --epochs 15
```

- On a normal laptop CPU, expect roughly 1-3 minutes per epoch per ~5,000 images -
  training a handful of classes for 15 epochs is very doable overnight or over a
  coffee break. Using all 38 classes will take considerably longer; consider training
  on a subset first, or use Google Colab (free GPU) if you want it faster - just run
  the same script there and download the resulting `model/` folder afterward.
- Progress, accuracy, and loss print to the terminal each epoch.
- When it finishes you'll have `model/plant_disease_model.h5`,
  `model/class_names.json`, `model/training_history.png`, and
  `model/confusion_matrix.png`.

**Tip:** if training gets interrupted, the `ModelCheckpoint` callback already saved the
best version up to that point, so you don't lose everything.

### 7. Run the app locally

```bash
streamlit run app.py
```

This opens the dashboard at `http://localhost:8501` in your browser. Upload a leaf
photo and you should see a prediction, confidence chart, and treatment advice.

### 8. (Optional) Quick command-line test

```bash
python predict.py --image path/to/some_leaf.jpg
```

---

## Deploying to Streamlit Community Cloud (streamlit.io)

1. Push this project to a **public GitHub repository** (required for the internship
   submission anyway). Make sure `model/plant_disease_model.h5` is actually committed -
   by default `.gitignore` excludes it (since trained models can be large), so either:
   - remove that line from `.gitignore` before your final commit, **or**
   - use [Git LFS](https://git-lfs.com/) if the file is over ~100 MB (GitHub's normal
     file size limit).
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **New app**, select this repository, branch `main`, and set the main file
   path to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install everything from `requirements.txt`
   automatically and give you a public URL like
   `https://your-app-name.streamlit.app` - that's the link you submit.

That's it - no separate server or Docker setup needed for this project size.

---

## Model details

- **Input size:** 224×224 RGB
- **Architecture:** 4-block CNN (Conv2D → BatchNorm → MaxPool, filters 32→64→128→256)
  → Global Average Pooling → Dense(256) → Dropout(0.4) → Softmax. Defined in
  `model.py`; there's also a commented-out MobileNetV2 transfer-learning option in the
  same file if you want a quicker path to higher accuracy on a GPU.
- **Augmentation:** rotation, shift, shear, zoom, and horizontal flip on the training
  split only (validation data is left un-augmented so metrics reflect real performance).
- **Callbacks:** early stopping, learning-rate reduction on plateau, and best-model
  checkpointing.

Actual accuracy depends entirely on how many classes/epochs you train with - check
your own `model/training_history.png` and `model/confusion_matrix.png` after training
and report those numbers honestly in your submission rather than a generic claimed
figure.

---

## Known limitations

- The disease knowledge base in `disease_info.py` only has entries for a handful of
  common classes (a few Tomato/Potato/Corn/Apple diseases) as examples - add more
  entries matching your dataset's exact folder names if you train on additional crops.
- Like any image classifier, it can be thrown off by blurry photos, multiple leaves in
  one frame, or unusual lighting/backgrounds - the app shows a low-confidence warning
  in those cases rather than pretending to be certain.
- This is trained on lab-photographed leaves (plain background). Accuracy on real
  field photos (complex backgrounds) will typically be lower unless you also augment
  training data with field-style images.

---

## Submission checklist (per the internship guidelines)

- [ ] Push this repo to a **public GitHub repository**
- [ ] Train the model locally and commit the `model/` folder (or link a hosted copy)
- [ ] Deploy `app.py` on Streamlit Community Cloud
- [ ] Submit the GitHub link, live app URL, and LinkedIn post link

---

## Credits

- Dataset: [PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
  by spMohanty and contributors.
- Built with TensorFlow/Keras, Streamlit, and scikit-learn.

## License

MIT - see `LICENSE`.
