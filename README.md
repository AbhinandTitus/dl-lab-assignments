# Deep Learning Lab Assignments

Collection of lab assignments for deep learning coursework (19EAC496 Deep Learning Open Lab).

---

## Assignments

### 1. Gesture Capture Tool (`gesture-capture/`)

An OpenCV and MediaPipe-based hand gesture dataset capture tool. It uses a webcam to detect and classify three hand gestures -- **stop**, **thumbs\_up**, and **peace** -- and saves cropped, resized images to a structured dataset directory.

**Features:**
- Real-time hand landmark detection via MediaPipe
- Rule-based gesture classification using finger extension heuristics
- Auto-capture mode with configurable stability buffer (consecutive matching frames) and cooldown timer
- Manual capture fallback (press `c`)
- HUD overlay showing counts, detection status, and capture mode
- Automatic center-crop and resize to 192x168 pixels
- Stops after reaching a configurable per-gesture quota (default: 100)

**Dependencies:**
```
opencv-python
mediapipe
```

**Usage:**
```bash
cd gesture-capture
pip install opencv-python mediapipe
python app.py
```

**Controls:**
| Key | Action |
|-----|--------|
| `a` | Toggle auto-capture on/off |
| `c` | Manual capture |
| `1` | Set manual gesture to "stop" |
| `2` | Set manual gesture to "thumbs_up" |
| `3` | Set manual gesture to "peace" |
| `q` | Quit |

---

### 2. Perceptron and MLP from Scratch (`labsheet4-mlp/`)

A Jupyter notebook implementing a single-layer Perceptron and a two-layer MLP entirely from scratch using NumPy. No ML frameworks are used for training.

**What students learn:**
- Theory of single-layer perceptrons: step activation, online learning rule, convergence on linearly separable data
- Theory of multi-layer perceptrons: sigmoid activation, binary cross-entropy loss, backpropagation
- Building reusable `Perceptron` and `TinyMLP` classes with `fit`, `predict`, `save`, and `load` methods
- Applying both models to toy binary-classification tasks (email spam filtering and credit risk approval)
- Saving and reloading trained model weights (`.npz` format)
- Interpreting training curves (mistakes per epoch, loss history)

**Notebook contents:**
1. Setup (NumPy only)
2. Theory recap (SLP and MLP math)
3. Perceptron implementation
4. TinyMLP implementation (optional extension)
5. Toy datasets: spam (9-D) and credit (4-D)
6. Training and evaluation on both tasks
7. Save/load and inference demo
8. Results checklist
9. Viva-style discussion questions

**Dependencies:**
```
numpy
jupyter
```

**Usage:**
```bash
cd labsheet4-mlp
pip install numpy jupyter
jupyter notebook Labsheet4_MLP.ipynb
```

---

## License

MIT
