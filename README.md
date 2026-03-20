# Sign Language Detection

A real-time sign language recognition system that uses a webcam to detect and classify hand signs. The model recognises three ASL signs — **hello**, **thanks**, and **iloveyou** — by tracking body keypoints over time with an LSTM-based neural network.

This is a learning and exploration project. Results are modest (see [Results](#results)), but the pipeline is complete end-to-end: from raw video frames all the way to live on-screen predictions.

---

## What It Does

- Opens a webcam feed and overlays coloured skeleton landmarks in real time
- Extracts holistic keypoints (pose, face, both hands) from each frame using MediaPipe
- Buffers 30 consecutive frames and feeds them as a sequence into an LSTM model
- Displays the predicted sign and a per-class probability bar on screen
- Only commits a prediction when the model is confident (threshold: 0.7) and the same class dominates the last 5 frames, reducing flickering

---

## Tech Stack

| Library | Purpose |
|---|---|
| Python 3 | Core language |
| OpenCV | Webcam capture and frame rendering |
| MediaPipe | Holistic landmark detection (pose + face + hands) |
| TensorFlow / Keras | LSTM model definition and training |
| NumPy | Keypoint arrays and sequence handling |
| scikit-learn | Train/test split, confusion matrix, accuracy score |

---

## How It Works

```
Webcam frame
    |
    v
MediaPipe Holistic  -->  1662 keypoints per frame
                         (132 pose + 1404 face + 63 left hand + 63 right hand)
    |
    v
Rolling buffer of 30 frames  -->  shape (30, 1662)
    |
    v
LSTM sequence model  -->  softmax probabilities over 3 classes
    |
    v
Stability filter (last 5 predictions + confidence threshold)
    |
    v
On-screen label and probability bars
```

### Keypoint Breakdown

MediaPipe Holistic extracts landmarks from four body regions per frame:

| Region | Landmarks | Values per landmark | Total |
|---|---|---|---|
| Pose | 33 | x, y, z, visibility | 132 |
| Face | 468 | x, y, z | 1404 |
| Left hand | 21 | x, y, z | 63 |
| Right hand | 21 | x, y, z | 63 |
| **Total** | | | **1662** |

---

## Model Architecture

A sequential LSTM network trained with the Adam optimiser and categorical cross-entropy loss.

```
Input: (30 frames, 1662 keypoints)
    |
LSTM(64,  return_sequences=True,  activation='relu')   -- 442,112 params
LSTM(128, return_sequences=True,  activation='relu')   --  98,816 params
LSTM(64,  return_sequences=False, activation='relu')   --  49,408 params
Dense(64, activation='relu')                           --   4,160 params
Dense(32, activation='relu')                           --   2,080 params
Dense(3,  activation='softmax')                        --      99 params
                                                       ----------------
                                          Total:         596,675 params
```

Trained for 2000 epochs with TensorBoard logging.

---

## Classes Detected

| Label | Sign |
|---|---|
| `hello` | Wave / open-hand greeting |
| `thanks` | Hand to chin moving forward |
| `iloveyou` | Combined I + L + Y handshape |

---

## Setup

**Prerequisites:** Python 3.8+ and a working webcam.

Install dependencies:

```bash
pip install opencv-python mediapipe tensorflow numpy scikit-learn matplotlib
```

No `requirements.txt` is included yet — the versions above are flexible as long as TensorFlow >= 2.x and MediaPipe >= 0.8.x are used.

---

## How to Run

The entire workflow lives in `model.ipynb`. Run the cells in order:

### 1. Collect training data

Open the notebook and run the **"Collect Keypoint Values"** section. The script opens your webcam and records 30 sequences of 30 frames per sign, saving each frame's keypoints as a `.npy` file under `MP_Data/`.

- 3 signs x 30 sequences x 30 frames = 2700 `.npy` files total
- A 2-second pause is inserted between sequences so you can reposition

### 2. Train the model

Run the **"Build and Train LSTM Neural Network"** section. Training runs for 2000 epochs. TensorBoard logs are written to `Logs/` so you can monitor loss in real time:

```bash
tensorboard --logdir Logs/
```

Save the trained weights:

```python
model.save('action.h5')
```

### 3. Evaluate

Run the **"Evaluation using Confusion Matrix and Accuracy"** section to compute the confusion matrix and overall accuracy on the held-out test set.

### 4. Run real-time detection

Run the **"Test in Real Time"** section. Press `q` to quit the webcam window.

> Note: the notebook uses `cv2.VideoCapture(1)` which targets a secondary camera. Change the index to `0` if you only have one webcam.

---

## Results

| Metric | Value |
|---|---|
| Test set size | 5 samples (5% split of 90 total) |
| Test accuracy | **60%** |

The 60% accuracy should be interpreted carefully:

- The test set is only 5 samples, so a single misclassification swings accuracy by 20 percentage points
- All 90 samples come from a single session with one person, so the model has not been exposed to variation in lighting, hand size, skin tone, or signing style
- The confusion matrix shows the model handles "thanks" well but sometimes confuses "hello" and "iloveyou"

In short: the model learns something real, but it is not robust enough for general use. This is expected given the dataset size.

---

## Potential Improvements

- **More data**: collect hundreds of sequences per sign, from multiple people and environments
- **Data augmentation**: flip frames horizontally, add small keypoint jitter
- **More classes**: extend beyond three signs to a fuller vocabulary
- **Proper train/val/test split**: with more data, use a proper validation set during training and a separate held-out test set
- **Hyperparameter search**: tune LSTM layer sizes, dropout, learning rate
- **Dropout / regularisation**: the model likely overfits on 90 samples; adding `Dropout` layers would help
- **Export to ONNX or TFLite**: for deployment on edge devices or in a web app
- **requirements.txt / conda env**: pin exact dependency versions for reproducibility

---

## Credits

This project was built following the tutorial by **Nicholas Renotte**:
[Sign Language Detection using ACTION RECOGNITION with Python | LSTM Deep Learning Model](https://www.youtube.com/watch?v=pDXdlXlaCco&t=1698s)
