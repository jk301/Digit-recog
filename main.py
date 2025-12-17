from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim



class CNN(nn.Module):

    def __init__(self, ):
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
        x = F.dropout(x,p=0.5,  training=self.training)
        x = self.fcl2(x)

        return x


def train(epoch):
    model.train()

    for batch_idx, (data, target) in enumerate(loader['train']):
        optimizer.zero_grad()
        output = model(data)
        loss = loss_func(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 20 == 0:

            print(f"Train Epoch = {epoch} [{batch_idx * len(data)}/{len(loader['train'].dataset)} ({100. * batch_idx / len(loader['train']):.0f}%)]\t{loss.item():.6f}")

def test():
    model.eval()

    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in loader['test']:
            output = model(data)
            test_loss += loss_func(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(loader['test'].dataset)

    print(f"\nTest set: Average loss: {test_loss: .4f}, Accuracy:{correct}/{len(loader['test'].dataset)} ({100. * correct / len(loader['test'].dataset):.0f})")


if __name__ == "__main__":
    #   getting the training data

    train_data = datasets.MNIST (
        root = 'data',
        train = True,
        transform = ToTensor(),
        download = True,
    )

    #   getting the test data

    test_data = datasets.MNIST (
        root = 'data',
        train = False,
        transform = ToTensor(),
        download = True
    )

    # Batching and shuffling the data

    loader = {

        "train" : DataLoader(
            train_data,
            batch_size=100,
            shuffle=True,
            num_workers=0
        ),

        "test" : DataLoader(
        test_data,
        batch_size=100,
        shuffle=True,
        num_workers=0
        ),
    }

    # loading the module in a class (inherit)

    model = CNN()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_func = nn.CrossEntropyLoss()

    for epoch in range(1, 11):
        train(epoch)
        test()
    
    # Save the model's parameters
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("Model saved successfully!")
