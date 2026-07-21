import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from captum.attr import IntegratedGradients, visualization as viz

# 1. Load Pre-trained Model (e.g., ResNet18)
model = models.resnet18(pretrained=True)
model.eval()

# 2. Prepare the Image
image_path = "/Users/minjung/Projects/nma/view0/train/000000000091.png"  # Replace with your image path
input_image = Image.open(image_path)
preprocess = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ]
)
input_tensor = preprocess(input_image)
input_batch = input_tensor.unsqueeze(0)  # Create a mini-batch as required by the model

# 3. Define target class
target_class = 309  # housefly

# 4. Initialize Captum Integrated Gradients
ig = IntegratedGradients(model)

# 5. Compute Attributions
attributions, delta = ig.attribute(
    input_batch, target=target_class, return_convergence_delta=True
)

# 6. Visualize the Attribution Map
# Convert the PyTorch tensor to a NumPy format compatible with visualization
attributions_sum = attributions.squeeze(0).cpu().detach().numpy().transpose(1, 2, 0)
original_image = input_tensor.cpu().detach().numpy().transpose(1, 2, 0)

viz.visualize_image_attr_multiple(
    attr=np.abs(attributions_sum),
    original_image=original_image,
    methods=["original_image", "heat_map"],
    signs=["all", "positive"],
)
