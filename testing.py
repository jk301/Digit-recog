import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageDraw
import tkinter as tk
from tkinter import filedialog
import numpy as np

# -------------------------------
# Define the CNN
# -------------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.convo1 = nn.Conv2d(1, 10, kernel_size=5)
        self.convo2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv_drop = nn.Dropout2d()
        self.fcl1 = nn.Linear(320, 50)
        self.fcl2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.convo1(x), 2))
        x = F.relu(F.max_pool2d(self.conv_drop(self.convo2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fcl1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fcl2(x)
        return x

# -------------------------------
# Load the saved model
# -------------------------------
model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=torch.device("cpu")))
model.eval()

# -------------------------------
# Image preprocessing
# -------------------------------
def predict_digit(img):
    # Convert to grayscale
    img = img.convert('L')

    # Invert colors if background is white
    img = ImageOps.invert(img)

    # Convert to numpy array
    img_array = np.array(img)

    # Crop to the bounding box of the digit
    coords = np.argwhere(img_array > 50)  # pixels > threshold
    if coords.size == 0:  # empty image
        return None
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    img_array = img_array[y0:y1, x0:x1]

    # Convert back to image
    img = Image.fromarray(img_array)

    # Resize while maintaining aspect ratio
    img.thumbnail((20, 20), Image.LANCZOS)

    # Create new 28x28 black canvas and paste digit in center
    new_img = Image.new('L', (28, 28), (0))
    left = (28 - img.width) // 2
    top = (28 - img.height) // 2
    new_img.paste(img, (left, top))

    # Normalize to [0,1]
    img_array = np.array(new_img, dtype=np.float32) / 255.0
    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)  # (1,1,28,28)

    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(dim=1).item()

    return pred


# -------------------------------
# Tkinter GUI
# -------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Digit Recognizer")

        # Canvas
        self.canvas = tk.Canvas(self, width=400, height=400, bg='white')
        self.canvas.pack(pady=10)

        # Label
        self.label = tk.Label(self, text="Draw/upload a digit then click 'Predict'", font=("Arial", 14))
        self.label.pack(pady=5)

        # Buttons stacked vertically
        self.predict_btn = tk.Button(self, text="Predict", width=20, command=self.predict)
        self.predict_btn.pack(pady=5)

        self.clear_btn = tk.Button(self, text="Clear", width=20, command=self.clear)
        self.clear_btn.pack(pady=5)

        self.upload_btn = tk.Button(self, text="Upload a File", width=20, command=self.upload_image)
        self.upload_btn.pack(pady=5)

        # Canvas drawing setup
        self.canvas.bind("<B1-Motion>", self.draw)
        self.image = Image.new("RGB", (400, 400), "white")
        self.drawn = ImageDraw.Draw(self.image)

    def draw(self, event):
        r = 7
        x, y = event.x, event.y
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill='black')
        self.drawn.ellipse([x - r, y - r, x + r, y + r], fill='black')

    def clear(self):
        self.canvas.delete("all")
        self.drawn.rectangle([0, 0, 400, 400], fill="white")
        self.label.config(text="Draw/upload a digit then click 'Predict'")

    def predict(self):
        digit = predict_digit(self.image)
        self.label.config(text=f"Prediction: {digit}")

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")]
        )
        if file_path:
            try:
                img = Image.open(file_path).convert("RGB")
                digit = predict_digit(img)
                self.label.config(text=f"Uploaded Image Prediction: {digit}")
            except Exception as e:
                self.label.config(text="Error: Unable to process image.")

# -------------------------------
# Run the app
# -------------------------------
if __name__ == "__main__":
    app = App()
    app.mainloop()
