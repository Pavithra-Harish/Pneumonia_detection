"""
Recreate Sequence Diagram - Ensure it's valid and readable
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'Arial'

fig, ax = plt.subplots(figsize=(8, 12))
ax.axis('off')
ax.set_xlim(0, 6)
ax.set_ylim(0, 13)

colors = ['#E3F2FD', '#FFF3E0', '#E8F5E9', '#EDE7F6', '#F3E5F5', '#E0F7FA', '#FFFDE7']

steps = [
    ('User Uploads\nX-ray Image', 'User selects and uploads\nchest X-ray image'),
    ('Flask Receives\nRequest', 'app/app.py receives\nPOST request with image'),
    ('Image\nPreprocessing', 'Resize 224x224\nNormalization\nAugmentation'),
    ('Load Models', 'Load ResNet-18 &\nDenseNet-121 from\nmodels/ folder'),
    ('Feature\nExtraction', 'Extract features using\nboth CNN models\nin parallel'),
    ('Ensemble\nPrediction', 'Weighted combination\nw=0.95, threshold >=0.65'),
    ('Generate\nGrad-CAM', 'Create attention\nheatmap visualization'),
    ('Return\nResult', 'Send prediction, confidence\nscore, and heatmap to user')
]

boxes = []
y = 11.5
for i, (title, desc) in enumerate(steps):
    box = FancyBboxPatch((0.8, y - 0.9), 4.4, 1.3,
                       boxstyle='round,pad=0.2',
                       facecolor=colors[i % len(colors)],
                       edgecolor='black', linewidth=2.5)
    ax.add_patch(box)
    ax.text(3, y - 0.25, title, ha='center', va='top',
           fontsize=14, fontweight='bold')
    ax.text(3, y - 0.6, desc, ha='center', va='top',
           fontsize=11)
    boxes.append((box, y))
    y -= 1.6

for i in range(len(boxes) - 1):
    y_start = boxes[i][1] - 0.9
    y_end = boxes[i+1][1] + 0.4
    arrow = FancyArrowPatch((3, y_start - 0.1), (3, y_end + 0.1),
                           arrowstyle='->', mutation_scale=22,
                           linewidth=3, color='black')
    ax.add_patch(arrow)

ax.text(3, 12.5, 'Sequence Diagram: Prediction Flow',
       ha='center', va='center', fontsize=18, fontweight='bold')

plt.tight_layout()
output_path = 'Sequence_Diagram.png'
plt.savefig(output_path, bbox_inches='tight', facecolor='white', edgecolor='none', format='png')
plt.close()

if os.path.exists(output_path):
    size = os.path.getsize(output_path)
    print(f"Sequence Diagram created successfully: {output_path} ({size} bytes)")
else:
    print("Error: File was not created")


