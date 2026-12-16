# Agri-Synapses: Tomato Leaf Disease Detection

A web app by Rajshahi College Science Club. Take or upload a photo of a tomato leaf and it predicts the disease, shows a confidence score and suggests solutions.

It uses a CNN built with TensorFlow/Keras, a FastAPI backend and a single HTML page as the frontend.

## 1. What to download

| Item | Notes |
|---|---|
| **Python 3.10** (64-bit) | [python.org/downloads](https://www.python.org/downloads/). On Windows, use the 3.10.11 installer and tick **Add python.exe to PATH**. |
| **Project code** | The `ml` and `web` folders |
| **Dataset** | Provided in the project's `dataset` folder |
| **Python libraries** | Listed in `requirements.txt` (several hundred MB) |
| **A web browser** | Chrome, Edge or Firefox |

A GPU is not required, but training on a CPU is much slower.

## 2. Folder structure

Arrange the folders exactly like this. The code finds files by these relative paths.

```
project/
├── README.md
├── requirements.txt
├── dataset/
│   ├── train/
│   │   ├── Bacterial_spot/
│   │   ├── Early_blight/
│   │   ├── Late_blight/
│   │   ├── Leaf_Mold/
│   │   ├── Septoria_leaf_spot/
│   │   ├── Spider_mites/
│   │   ├── Target_Spot/
│   │   ├── Tomato_Yellow_Leaf_Curl_Virus/
│   │   ├── Tomato_mosaic_virus/
│   │   └── healthy/
│   └── test/              (same 10 folders)
├── ml/
│   ├── train_model.py
│   └── predict.py
├── web/
│   ├── main.py
│   ├── disease_data.py
│   ├── templates/index.html
│   └── static/images/
└── models/                (created by training)
    └── tomato_cnn.h5
```

If your download gave you `ml/ml` or `web/web`, move the inner folder up so there is only one level.

**Folder names matter.** The model numbers the classes by sorted folder name, and `predict.py` expects the order above. Keep `healthy` in lowercase: `Healthy` would sort third and give wrong results without any error. Names with a shared prefix, such as `Tomato___Early_blight`, are fine if every folder has the same prefix.

## 3. Setup

Open a terminal in the `project` folder.

**Windows**
```
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS (Apple Silicon)**
```
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 4. Train the model

```
python ml/train_model.py
```

This trains for 25 epochs and saves `models/tomato_cnn.h5` (about 255 MB). Check that the printed `CLASS ORDER` matches the list in section 2.

Skip this step if you already have `tomato_cnn.h5`; just put it in `models/`.

## 5. Run the app

```
cd web
python main.py
```

Open <http://localhost:8000>. The badge at the top should say **API online**. Then start the camera or upload a leaf image (JPG, PNG or WEBP, up to 10 MB). Uploaded images are deleted after 5 minutes while the server is running.

Press `Ctrl+C` to stop.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named ...` | Activate `venv`, then run `pip install -r requirements.txt` again. |
| Error loading `tomato_cnn.h5` | Train the model first (section 4). |
| `FileNotFoundError` for `dataset/train` | Check the folder structure (section 2). |
| Port 8000 already in use | Close the other program using it. |
| Camera does not open | Allow camera access, or upload an image instead. |
| Page on a phone says **API offline** | `index.html` uses `http://localhost:8000`. Change `const API = 'http://localhost:8000';` to `const API = '';`. Phone camera access also needs HTTPS; upload still works over HTTP. |

## Known issues

- **Leaf Mold and Target Spot show "Information not available".** In `web/disease_data.py`, rename the key `"Leaf_mold"` to `"Leaf_Mold"` and `"Target_spot"` to `"Target_Spot"`.
- In `disease_data.py`, a comma is missing after the "Sanitize Tools" line, so two tips appear merged. Early blight and Late blight each list one tip twice.
- Training uses the `test` folder for validation, so it is not a fully independent test.
- The model only knows these 10 tomato classes. It will still give one of them for any other picture.