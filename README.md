![Image Tagging · Tkinter original project banner](docs/assets/banner.svg)

# Image Tagging · Tkinter

A desktop TensorFlow interface for selecting a local image and viewing a CIFAR-10 class prediction and confidence.

![Python](docs/assets/badges/python.svg) ![TensorFlow](docs/assets/badges/tensorflow.svg)

![Image Tagging · Tkinter source-based architecture](docs/assets/architecture.svg)

*Diagram reflects the current source, not proposed production infrastructure.*

## Installation and desktop usage

A desktop TensorFlow interface for classifying an uploaded image into one of
the ten CIFAR-10 classes. The application resizes RGB images to 32×32 and shows
the predicted class and confidence. A confidence cutoff is a UI heuristic,
not a validated detector for images outside the dataset.

## Local setup

```sh
git clone https://github.com/ShreySharma15/ImageTagging_Tkinter.git
cd ImageTagging_Tkinter
python -m venv .venv
# Activate .venv for your shell before installing.
python -m pip install -r requirements.txt
```

Python must include working Tk/Tkinter support for your operating system.
The `tk` pip entry in the existing requirements does not replace the OS/Python
Tk runtime. The listed lower bounds are not a tested environment lock.

Before running, place a trusted compatible **`cifar10_cnn_model.h5`** next to
`image_classifier_app.py`. The model is absent from this repository and ignored
by Git. A companion model and training notebook are available in
[ImageClassifier](https://github.com/ShreySharma15/ImageClassifier).
The expected input is normalized 32×32 RGB and the output is ten class scores.
Check TensorFlow/model compatibility in the environment you select.

```sh
python image_classifier_app.py
```

Choose **Upload Image** to select a local PNG/JPEG image. The model file must
already be present; no provider account or environment variables are required.
Matplotlib and scikit-learn remain in the original requirements pending a
separate dependency review; the inference script does not import them.

## Files

- `image_classifier_app.py`: actual application entry point.
- `requirements.txt`: existing Python dependencies, unchanged.
- `.gitignore`: excludes local models, data, environments and caches.

## Author

Shrey Sharma · SRM University, KTR Campus


A genuine desktop inference screenshot is unavailable because the required external model is absent. The banner is original documentation artwork, not a fabricated app window. No model or dependency was installed for this refresh.


## Attribution and verification

Original author credit: Shrey Sharma. Application source, dependencies, existing assets and licensing are preserved. No new build, model training, dependency installation or provider/database test is claimed by this documentation refresh. [Technology icon notices](docs/assets/badges/THIRD_PARTY_NOTICES.md). No project software licence was added.
