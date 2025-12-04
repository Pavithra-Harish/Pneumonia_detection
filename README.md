# Chest X-ray Pneumonia Detection

A deep learning project for detecting pneumonia from chest X-ray images using ResNet and DenseNet models with Grad-CAM visualization and a Flask web application.

## Project Structure

```
.
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ data/
│  │  ├─ dataset.py
│  │  └─ transforms.py
│  ├─ models/
│  │  ├─ resnet_model.py
│  │  └─ densenet_model.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ ensemble.py
│  ├─ explain/
│  │  └─ gradcam.py
│  └─ utils/
│     ├─ metrics.py
│     └─ common.py
├─ app/
│  ├─ app.py
│  └─ templates/
│     └─ index.html
└─ data/
   ├─ raw/            
   ├─ processed/
   └─ samples/
```

## Features

- **Dual Model Architecture**: ResNet and DenseNet for robust pneumonia detection
- **Ensemble Learning**: Combines predictions from both models for improved accuracy
- **Grad-CAM Visualization**: Explainable AI with attention heatmaps
- **Flask Web Application**: User-friendly interface for image upload and prediction
- **Comprehensive Evaluation**: Multiple metrics and visualization tools

## 🚀 QUICK START (For Project Guide)

### Easiest Way - Double Click!
1. **Double-click** `run.bat` file (Windows)
2. **Wait** for the system to start
3. **Open Microsoft Edge** and go to: `http://localhost:5000`
4. **Upload** any chest X-ray image
5. **View** the AI prediction results!

### Alternative - Command Line
```bash
python run.py
```
Then open http://localhost:5000 in your browser.

---

## 📋 Setup Instructions (For Development)

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd pneumonia-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare data**
   - Place chest X-ray images in `data/raw/`
   - Run data preprocessing scripts
   - Images should be organized in subdirectories: `normal/` and `pneumonia/`

### Usage

#### Training Models
```bash
# Train ResNet model
python src/train.py --model resnet --epochs 100

# Train DenseNet model  
python src/train.py --model densenet --epochs 100
```

#### Evaluation
```bash
# Evaluate models
python src/evaluate.py --model resnet
python src/evaluate.py --model densenet
```

#### Ensemble Prediction
```bash
python src/ensemble.py --image_path path/to/image.jpg
```

#### Web Application
```bash
python app/app.py
```
Then open http://localhost:5000 in your browser.

## Data

The project expects chest X-ray images in the following format:
- **Normal**: Images without pneumonia
- **Pneumonia**: Images with pneumonia (bacterial or viral)

## Model Performance

- **ResNet**: Baseline performance metrics
- **DenseNet**: Enhanced feature extraction
- **Ensemble**: Combined prediction accuracy

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Chest X-ray dataset contributors
- PyTorch and torchvision teams
- Flask web framework
- Grad-CAM implementation references
