from dataset import get_dataloaders

train_loader, val_loader, classes = get_dataloaders("data")

print("Classes:", classes)
print("Train batches:", len(train_loader))
print("Val batches:", len(val_loader))