"""
Grad-CAM implementation for pneumonia detection models.
Generates attention heatmaps to explain model predictions.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class GradCAM:
    """
    Grad-CAM implementation for visualizing model attention.
    """
    
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model
            target_layer: Target layer for feature extraction
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.features = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def fw_hook(module, inp, out):
            self.features = out.detach()

        def bw_hook(module, grad_in, grad_out):
            # grad_out is a tuple; [0] is gradient w.r.t. output of the layer
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(fw_hook)
        # Use full backward hook for newer PyTorch versions
        if hasattr(self.target_layer, "register_full_backward_hook"):
            self.target_layer.register_full_backward_hook(bw_hook)
        else:
            self.target_layer.register_backward_hook(bw_hook)
    
    def _forward_hook(self, module, input, output):
        """Forward hook to capture features."""
        self.features = output
    
    def _backward_hook(self, module, grad_input, grad_output):
        """Backward hook to capture gradients."""
        self.gradients = grad_output[0]
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_image: Input image tensor of shape (1, C, H, W)
            target_class: Target class index (None for predicted class)
            
        Returns:
            np.ndarray: Grad-CAM heatmap normalized to [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_image)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        # Backward pass for the selected class
        score = logits[:, target_class]
        score.backward(retain_graph=True)

        # Gradients and activations
        gradients = self.gradients  # (B, C, H, W)
        activations = self.features  # (B, C, H, W)

        # Global average pooling over spatial dimensions to get weights
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (B, C, 1, 1)

        # Weighted sum of activations
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (B, 1, H, W)
        cam = F.relu(cam)

        cam = cam[0, 0].detach().cpu().numpy()
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        return cam
    
    def visualize(self, input_image, heatmap, alpha=0.4):
        """
        Visualize Grad-CAM heatmap overlaid on input image.
        
        Args:
            input_image: Original input image as PIL Image or numpy array (H, W, 3)
            heatmap: Grad-CAM heatmap in [0, 1]
            alpha: Transparency factor for overlay
            
        Returns:
            np.ndarray: Visualization image (H, W, 3) in RGB
        """
        if isinstance(input_image, Image.Image):
            img = np.array(input_image.convert("RGB"))
        else:
            img = input_image

        h, w, _ = img.shape
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = np.clip(alpha * heatmap_color + (1 - alpha) * img, 0, 255).astype(
            np.uint8
        )
        return overlay


class PneumoniaGradCAM:
    """
    Specialized Grad-CAM for pneumonia detection models.
    """
    
    def __init__(self, model, model_type='resnet'):
        """
        Initialize pneumonia-specific Grad-CAM.
        
        Args:
            model: Trained pneumonia detection model
            model_type: Type of model ('resnet' or 'densenet')
        """
        self.model = model
        self.model_type = model_type
        
        # Set target layer based on model type
        self.target_layer = self._get_target_layer()
        
        # Initialize Grad-CAM
        self.gradcam = GradCAM(model, self.target_layer)
    
    def _get_target_layer(self):
        """
        Get the appropriate target layer for feature extraction.
        
        Returns:
            torch.nn.Module: Target layer
        """
        # The wrapped models are PneumoniaResNet / PneumoniaDenseNet, which expose
        # the underlying torchvision model as `.model`.
        backbone = getattr(self.model, "model", self.model)

        if self.model_type.lower() == "resnet":
            # Last convolutional block of ResNet-18
            return backbone.layer4[-1]
        elif self.model_type.lower() == "densenet":
            # Last dense block of DenseNet-121
            return backbone.features.denseblock4
        else:
            raise ValueError(f"Unsupported model_type for Grad-CAM: {self.model_type}")
    
    def explain_prediction(self, input_image, save_path=None):
        """
        Generate explanation for model prediction.
        
        Args:
            input_image: Preprocessed input tensor of shape (1, C, H, W)
            save_path: Path to save visualization (optional)
            
        Returns:
            tuple: (pred_class_idx, confidence, heatmap, visualization_np)
        """
        device = next(self.model.parameters()).device
        x = input_image.to(device)

        # Get prediction (no gradients needed here)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0, pred_idx].item())

        # Generate Grad-CAM for the predicted class
        heatmap = self.gradcam.generate_cam(x, target_class=pred_idx)

        # We don't know the original image here; visualization is handled by caller.
        # Return heatmap only; caller can overlay on original image.
        return pred_idx, confidence, heatmap, None
    
    def batch_explain(self, image_paths, output_dir):
        """
        Generate explanations for multiple images.
        
        Args:
            image_paths: List of image paths
            output_dir: Directory to save explanations
        """
        os.makedirs(output_dir, exist_ok=True)
        for img_path in image_paths:
            img = Image.open(img_path).convert("RGB")
            # Placeholder: preprocessing should mirror training; omitted for brevity
            raise NotImplementedError("batch_explain is not wired into the app.")













































