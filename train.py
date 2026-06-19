from model import get_resnet50,get_efficientnet
from data import get_dataloader
from evaluate import evaluate
import torch
import torch.nn as nn
import wandb

wandb.init(
    project="pet-classification",
    name="efficientnet"
)

train_loader,test_loader=get_dataloader()
device=torch.device("mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available()
                    else "cpu")

def train(model,train_loader,epochs=10):
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),lr=1e-3)
    model.to(device)
    model.train()
    for epoch in range(epochs):
        running_loss=0.0
        for images,labels in train_loader:
            images=images.to(device)
            labels=labels.to(device)
            optimizer.zero_grad()
            score = model(images)
            loss=criterion(score,labels)
            loss.backward()
            optimizer.step()
            running_loss+=loss.item()
        avg_loss=running_loss/len(train_loader)
        wandb.log({"loss": avg_loss})
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss}")

    torch.save(model.state_dict(),"efficientnet.pth")

model=get_efficientnet(num_classes=2)
train(model,train_loader,epochs=1)

accuracy=evaluate(model,test_loader)
print(f"Test Accuracy: {accuracy:.2f}%")
