import torch
import torch.nn.functional as F
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import random
from model import NeuralNetwork

device = "cuda" if torch.cuda.is_available() else "cpu"

model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
model.eval()

test_data = datasets.MNIST(root="data", train=False, download=True, transform=ToTensor())

idx = random.randint(0, len(test_data) - 1)
img, label = test_data[idx]
img_for_model = img.unsqueeze(0).to(device)

with torch.no_grad():
    pred_logits = model(img_for_model)
    probabilities = F.softmax(pred_logits, dim=1)
    predicted_label = probabilities.argmax(1).item()

plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"True: {label}, Pred: {predicted_label}")
plt.show()