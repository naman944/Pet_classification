from model import get_resnet50
from data import get_dataloader
import torch
import torch.nn as nn
import wandb


device=torch.device("mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available()
                    else "cpu")
train_loader,test_loader=get_dataloader()

def evaluate(model,test_loader):
    model.to(device)
    model.eval()
    with torch.no_grad():
        total=0
        correct=0
        for images,labels in test_loader:
            images=images.to(device)
            labels=labels.to(device)
            score=model(images)
            _,predicted=torch.max(score.data,1)
            total+=labels.size(0)
            correct+=(predicted==labels).sum().item()
        accuracy=100*correct/total
        wandb.log({"accuracy": accuracy})
    return accuracy

