import torch
import os
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import cv2
import numpy as np
import gradio as gr

base_dir = os.path.dirname(os.path.abspath(__file__))

transform = transforms.ToTensor()
train_data = datasets.MNIST(root=os.path.join(base_dir, 'data'), train=True, download=True, transform=transform)
test_data = datasets.MNIST(root=os.path.join(base_dir, 'data'), train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

class numCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = torch.relu(x)
        x = self.fc3(x)
        x = torch.relu(x)
        x = self.fc4(x)
        return x


model = numCNN()


loss_fn = nn.CrossEntropyLoss()

model_path = os.path.join(base_dir, 'number_recog_model.pth')

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path))
    print("Loaded model")
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        model.train()

        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), model_path)
    print("Saved model")

model.eval()
total_loss = 0
correct = 0
with torch.no_grad():
    for valid_images, valid_labels in test_loader:
        valid_outputs = model(valid_images)
        valid_loss = loss_fn(valid_outputs, valid_labels)
        total_loss += valid_loss.item()
        _, predicted = torch.max(valid_outputs.data, 1)
        correct += (predicted == valid_labels).sum().item()

os.chdir("/tmp")

def preprocess(image):
    image = cv2.cvtColor(image["composite"], cv2.COLOR_RGBA2GRAY)
    image = 255 - image
    ys, xs = np.nonzero(image)
    if len(xs) == 0:
        return None
    image = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = image.shape
    scale = 20 / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = image

    tensor = torch.tensor(canvas, dtype=torch.float32) / 255
    return tensor.unsqueeze(0).unsqueeze(0)

def predict(image):
    tensor = preprocess(image)
    if tensor is None:
        return None
    with torch.no_grad():
        out = model(tensor)
    return out.argmax(dim=1).item()

output = gr.Interface(inputs=gr.ImageEditor(brush=gr.Brush(default_size=2), canvas_size=(280, 280), image_mode='RGBA'), fn=predict, outputs="number", title="Digit Recog", description="Draw a digit (0-9)")
output.launch(inbrowser=True, share=True)