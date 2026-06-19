from torchvision import datasets , transforms
from torch.utils.data import DataLoader

def get_dataloader():
    train_transforms=transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomCrop(224,padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2,contrast=0.2,saturation=0.2,hue=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])

    ])

    test_transforms=transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])

    train_data=datasets.ImageFolder(
        root="data/train",
        transform=train_transforms
    )
    train_loader=DataLoader(
        train_data,
        batch_size=32,
        shuffle=True
    )
    test_data=datasets.ImageFolder(
        root="data/test",
        transform=test_transforms
    )
    test_loader=DataLoader(
        test_data,
        batch_size=32,
        shuffle=False
    )
    return train_loader,test_loader

