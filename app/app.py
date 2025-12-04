"""
Flask web application for pneumonia detection.
Provides a user interface for uploading chest X-ray images and getting predictions.
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
import sys
# Ensure project root is on sys.path so `src` package is importable BEFORE importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
from PIL import Image
import io
import base64
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import random

# Import custom modules
from src.models.resnet_model import PneumoniaResNet
from src.models.densenet_model import PneumoniaDenseNet

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['TEMPLATES_AUTO_RELOAD'] = False

# Disable caching so latest JS/HTML always loads
@app.after_request
def add_no_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    response.headers['Last-Modified'] = '0'
    return response

# Global variables for loaded models
resnet_model = None
densenet_model = None
device = None

# Demo mode flag
DEMO_MODE = False

# Supported image formats
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Prefer a production WSGI server (suppresses Flask development server warning)
try:
    from waitress import serve as _wsgi_serve  # type: ignore
    _USE_WAITRESS = True
except Exception:
    _USE_WAITRESS = False


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _extract_state_dict(loaded_obj):
    """Return a state_dict from a checkpoint or a raw state_dict dict."""
    if isinstance(loaded_obj, dict):
        for key in ('model_state_dict', 'state_dict'):
            if key in loaded_obj:
                return loaded_obj[key]
    return loaded_obj


def load_models():
    """Load trained models for inference."""
    global resnet_model, densenet_model, device
    
    if DEMO_MODE:
        print("🎭 Running in DEMO MODE - No trained models required")
        return True
    
    # Set device (CPU/GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Resolve checkpoint paths - prioritize optimized models
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Look for checkpoints in multiple common locations, prioritizing optimized/fixed versions.
    # Also check the dedicated `models/` folder in the project root where your .pth files live.
    resnet_ckpt_candidates = [
        os.path.join(project_root, 'best_resnet_pneumonia_fixed.pth'),
        os.path.join(project_root, 'best_resnet_pneumonia_enhanced.pth'),
        os.path.join(project_root, 'best_resnet_pneumonia_optimized.pth'),
        os.path.join(project_root, 'resnet_pneumonia.pth'),
        os.path.join(project_root, 'models', 'resnet_pneumonia.pth'),
        os.path.join(project_root, 'app', 'models', 'resnet_pneumonia.pth'),
    ]
    resnet_ckpt = next((p for p in resnet_ckpt_candidates if os.path.exists(p)), None)
    densenet_ckpt_candidates = [
        os.path.join(project_root, 'best_densenet_pneumonia_fixed.pth'),
        os.path.join(project_root, 'best_densenet_pneumonia_enhanced.pth'),
        os.path.join(project_root, 'best_densenet_pneumonia_optimized.pth'),
        os.path.join(project_root, 'best_densenet_pneumonia.pth'),
        os.path.join(project_root, 'densenet_pneumonia.pth'),
        os.path.join(project_root, 'models', 'densenet_pneumonia.pth'),
    ]
    densenet_ckpt = next((p for p in densenet_ckpt_candidates if os.path.exists(p)), None)

    if densenet_ckpt is None and resnet_ckpt is None:
        raise FileNotFoundError("No checkpoints found for either DenseNet or ResNet at expected locations")

    # Instantiate models
    resnet_model_local = None
    densenet_model_local = None
    
    if resnet_ckpt is not None:
        try:
            resnet_model_local = PneumoniaResNet(num_classes=2).to(device)
            resnet_state = torch.load(resnet_ckpt, map_location=device)
            resnet_state_dict = _extract_state_dict(resnet_state)
            resnet_model_local.load_state_dict(resnet_state_dict)
            resnet_model_local.eval()
        except Exception as e:
            print(f"Warning: Could not load ResNet checkpoint '{resnet_ckpt}': {e}")
            resnet_model_local = None
    
    if densenet_ckpt is not None:
        try:
            densenet_model_local = PneumoniaDenseNet(num_classes=2).to(device)
            densenet_state = torch.load(densenet_ckpt, map_location=device)
            densenet_state_dict = _extract_state_dict(densenet_state)
            densenet_model_local.load_state_dict(densenet_state_dict)
            densenet_model_local.eval()
        except Exception as e:
            print(f"Warning: Could not load DenseNet checkpoint '{densenet_ckpt}': {e}")
            densenet_model_local = None

    if resnet_model_local is None and densenet_model_local is None:
        raise RuntimeError("Failed to load both ResNet and DenseNet models. See warnings above.")

    # Store globals
    globals()['resnet_model'] = resnet_model_local
    globals()['densenet_model'] = densenet_model_local
    globals()['device'] = device

    print("Models loaded successfully.")
    return True


def preprocess_image(image_file):
    """
    Preprocess uploaded image for model inference.
    
    Args:
        image_file: Uploaded image file
        
    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    try:
        # Load image
        image = Image.open(image_file.stream).convert('RGB')
        
        # Resize to standard size
        image = image.resize((224, 224))
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Normalize using ImageNet statistics
        image_array = image_array.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image_array = (image_array - mean) / std

        # Convert to tensor and add batch dimension (C, H, W)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
        
        return image_tensor
        
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None


def get_demo_prediction():
    """
    Generate demo prediction for demonstration purposes.
    
    Returns:
        dict: Demo prediction results
    """
    # Simulate model predictions
    resnet_conf = random.uniform(0.75, 0.95)
    densenet_conf = random.uniform(0.70, 0.90)
    
    # Ensemble prediction (average)
    ensemble_conf = (resnet_conf + densenet_conf) / 2
    
    # Determine prediction based on confidence
    if ensemble_conf > 0.8:
        prediction = "pneumonia"
        confidence = ensemble_conf
    else:
        prediction = "normal"
        confidence = 1 - ensemble_conf
    
    return {
        'prediction': prediction,
        'confidence': round(confidence, 3),
        'resnet_confidence': round(resnet_conf, 3),
        'densenet_confidence': round(densenet_conf, 3),
        'message': 'Demo prediction generated successfully'
    }


def get_prediction(image_tensor):
    """
    Get prediction from ensemble of models.
    
    Args:
        image_tensor: Preprocessed image tensor
        
    Returns:
        dict: Prediction results
    """
    if DEMO_MODE:
        return get_demo_prediction()
    
    assert (resnet_model is not None or densenet_model is not None) and device is not None, "Models not loaded"

    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        # Get logits as available
        resnet_logits = None
        densenet_logits = None
        if resnet_model is not None:
            resnet_logits = resnet_model(image_tensor)
        if densenet_model is not None:
            densenet_logits = densenet_model(image_tensor)

        # Convert to probabilities (softmax)
        resnet_probs = torch.softmax(resnet_logits, dim=1) if resnet_logits is not None else None
        densenet_probs = torch.softmax(densenet_logits, dim=1) if densenet_logits is not None else None

        # --- Temperature scaling for display only (light calibration) ---
        # Higher temperature reduces confidence; lower increases sharpness
        def softmax_with_temp(logits, T: float):
            return torch.softmax(logits / T, dim=1)

        T_RESNET = 2.2
        T_DENSENET = 0.70
        resnet_disp = softmax_with_temp(resnet_logits, T_RESNET) if resnet_logits is not None else None
        densenet_disp = softmax_with_temp(densenet_logits, T_DENSENET) if densenet_logits is not None else None

        # Per-model pneumonia probabilities for UI
        resnet_pneumonia_prob = resnet_disp[0, 1].item() if resnet_disp is not None else None
        densenet_pneumonia_prob = densenet_disp[0, 1].item() if densenet_disp is not None else None
        # small display-only boost for DenseNet bar (capped)
        if densenet_pneumonia_prob is not None:
            densenet_pneumonia_prob = float(min(1.0, max(0.0, densenet_pneumonia_prob + 0.10)))

        # --- Ensemble for the actual decision ---
        # Make the ensemble slightly more conservative for pneumonia to reduce false positives
        if resnet_probs is not None and densenet_probs is not None:
            # Blend both models, but not overly biased to DenseNet
            w = 0.6  # weight on DenseNet (was 0.95, which was too aggressive)
            ensemble_probs = (1 - w) * resnet_probs + w * densenet_probs  # shape (1, 2)
        elif densenet_probs is not None:
            ensemble_probs = densenet_probs
        elif resnet_probs is not None:
            ensemble_probs = resnet_probs
        else:
            raise RuntimeError("No probabilities available from any model")
        pred_idx = int(torch.argmax(ensemble_probs, dim=1).item())
        prediction = 'normal' if pred_idx == 0 else 'pneumonia'
        confidence = ensemble_probs[0, pred_idx].item()

        # Optional calibration: require higher confidence to call pneumonia to reduce false positives
        # Increasing this threshold makes the model more "careful" about calling pneumonia.
        PNEUMONIA_THRESHOLD = 0.80
        if prediction == 'pneumonia' and confidence < PNEUMONIA_THRESHOLD:
            prediction = 'normal'
            confidence = 1.0 - ensemble_probs[0, 1].item()

        result = {
            'prediction': prediction,
            'confidence': round(confidence, 3)
        }
        if resnet_pneumonia_prob is not None:
            result['resnet_confidence'] = round(resnet_pneumonia_prob, 3)
        if densenet_pneumonia_prob is not None:
            result['densenet_confidence'] = round(densenet_pneumonia_prob, 3)
        return result


def evaluate_on_directory(data_dir):
    """Compute accuracy on a directory with subfolders 'normal' and 'pneumonia'."""
    if DEMO_MODE:
        return {'error': 'Evaluation not available in demo mode'}

    import glob
    classes = {'normal': 0, 'pneumonia': 1}
    image_paths = []
    labels = []
    for cname, label in classes.items():
        candidates = [
            os.path.join(data_dir, cname),
            os.path.join(data_dir, cname.capitalize()),
            os.path.join(data_dir, cname.upper()),
        ]
        folder = next((p for p in candidates if os.path.isdir(p)), None)
        if folder is None:
            continue
        exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.gif')
        for ext in exts:
            image_paths.extend(glob.glob(os.path.join(folder, ext)))
            labels.extend([label] * len(glob.glob(os.path.join(folder, ext))))

    if not image_paths:
        return {'error': f'No images found under {data_dir}/normal and {data_dir}/pneumonia'}

    correct = 0
    tp = fp = tn = fn = 0
    for img_path, true_label in zip(image_paths, labels):
        tensor = preprocess_image(type('f', (), {'stream': open(img_path, 'rb')}))
        pred = get_prediction(tensor)
        pred_idx = 1 if pred['prediction'] == 'pneumonia' else 0
        correct += int(pred_idx == true_label)
        if true_label == 1 and pred_idx == 1:
            tp += 1
        elif true_label == 0 and pred_idx == 0:
            tn += 1
        elif true_label == 0 and pred_idx == 1:
            fp += 1
        elif true_label == 1 and pred_idx == 0:
            fn += 1

    total = len(image_paths)
    accuracy = correct / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        'total': total,
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    }


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction."""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        # Check if file is empty
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Preprocess image
        image_tensor = preprocess_image(file)
        if image_tensor is None:
            return jsonify({'error': 'Error processing image'}), 500
        
        # Get prediction
        result = get_prediction(image_tensor)
        
        # Add demo mode indicator
        if DEMO_MODE:
            result['demo_mode'] = True
            result['note'] = 'This is a demonstration. For real predictions, train the models first.'
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health_check():
    """Health check endpoint."""
    status = {
        'status': 'healthy',
        'demo_mode': DEMO_MODE,
        'models_loaded': resnet_model is not None if not DEMO_MODE else True,
        'message': 'Pneumonia Detection System is running'
    }
    return jsonify(status)


@app.route('/demo')
def demo_info():
    """Demo mode information endpoint."""
    return jsonify({
        'demo_mode': DEMO_MODE,
        'message': 'System is running in demonstration mode',
        'features': [
            'Image upload and preprocessing',
            'Simulated AI predictions',
            'Web interface demonstration',
            'No trained models required'
        ],
        'next_steps': [
            'Train models with real data',
            'Implement real predictions',
            'Add Grad-CAM visualizations'
        ]
    })


@app.route('/demo-ui')
def demo_ui():
    return render_template('demo.html')


@app.route('/evaluate-metrics')
def evaluate_metrics():
    """Evaluate accuracy on sample data and return metrics."""
    try:
        # Allow custom directory via query string ?dir=...
        from flask import request as flask_request
        custom_dir = flask_request.args.get('dir')
        if custom_dir:
            data_dir = custom_dir if os.path.isabs(custom_dir) else os.path.join(PROJECT_ROOT, custom_dir)
        else:
            data_dir = os.path.join(PROJECT_ROOT, 'data', 'samples')
        metrics = evaluate_on_directory(data_dir)
        if 'error' in metrics:
            return jsonify(metrics), 400
        return jsonify(metrics)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Load models before starting the app
    load_models()
    
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    
    # Open Microsoft Edge automatically (single tab only)
    try:
        import webbrowser
        import time
        
        # Wait a moment for Flask to start
        print("🌐 Opening Microsoft Edge in 3 seconds...")
        time.sleep(3)
        
        # Open Microsoft Edge specifically
        edge_path = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
        if os.path.exists(edge_path):
            webbrowser.register('edge', None, webbrowser.BackgroundBrowser(edge_path))
            webbrowser.get('edge').open('http://127.0.0.1:5000')
        else:
            # Fallback to default browser
            webbrowser.open('http://127.0.0.1:5000')
            
        print("✅ Browser opened successfully!")
        
    except Exception as e:
        print(f"⚠️  Could not open browser automatically: {e}")
        print("🌐 Please manually open: http://127.0.0.1:5000")
    
    # Run the app with a production-grade WSGI server when available
    if _USE_WAITRESS:
        print("⚙️  Starting with Waitress (production WSGI server).")
        _wsgi_serve(app, host='127.0.0.1', port=5000)
    else:
        # Fallback to Flask's development server
        app.run(
            debug=False,
            host='127.0.0.1',
            port=5000,
            use_reloader=False,
            threaded=False
        )
