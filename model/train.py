import sys
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import json

from model.model import DefectClassifier

DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MONITOR_DIR = os.path.join(BASE_DIR, 'monitoring', 'tensorboard_logs')

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MONITOR_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

data = np.load(os.path.join(DATA_DIR, 'processed_data.npz'))
X_train = torch.FloatTensor(data['X_train'])
y_train = torch.LongTensor(data['y_train'])
X_val = torch.FloatTensor(data['X_val'])
y_val = torch.LongTensor(data['y_val'])
X_test = torch.FloatTensor(data['X_test'])
y_test = torch.LongTensor(data['y_test'])

N_FEATURES = X_train.shape[1]
N_CLASSES = len(torch.unique(y_train))
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 0.001
PATIENCE = 20

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

model = DefectClassifier(input_size=N_FEATURES, num_classes=N_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=7
)

writer = SummaryWriter(MONITOR_DIR)

best_val_loss = float('inf')
patience_counter = 0
best_model_state = None

history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': [],
    'lr': [],
}

print("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    train_preds = []
    train_targets = []

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)
        _, preds = torch.max(outputs, 1)
        train_preds.extend(preds.cpu().numpy())
        train_targets.extend(y_batch.cpu().numpy())

    train_loss /= len(train_loader.dataset)
    train_acc = accuracy_score(train_targets, train_preds)

    model.eval()
    val_loss = 0.0
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            val_loss += loss.item() * X_batch.size(0)
            _, preds = torch.max(outputs, 1)
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(y_batch.cpu().numpy())

    val_loss /= len(val_loader.dataset)
    val_acc = accuracy_score(val_targets, val_preds)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    history['lr'].append(current_lr)

    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    writer.add_scalar('Accuracy/train', train_acc, epoch)
    writer.add_scalar('Accuracy/val', val_acc, epoch)
    writer.add_scalar('LR', current_lr, epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_model_state = model.state_dict().copy()
        torch.save(best_model_state, os.path.join(MODEL_DIR, 'best_model.pth'))
    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f} | Patience: {patience_counter}/{PATIENCE}")

    if patience_counter >= PATIENCE:
        print(f"Early stopping triggered at epoch {epoch+1}")
        break

model.load_state_dict(best_model_state)
torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'best_model.pth'))

np.savez(os.path.join(REPORTS_DIR, 'history.npz'),
         train_loss=history['train_loss'], train_acc=history['train_acc'],
         val_loss=history['val_loss'], val_acc=history['val_acc'],
         lr=history['lr'])

print("\nTraining complete. Best model saved.")
print(f"Best val_loss: {best_val_loss:.4f}")

model.eval()
test_preds = []
test_targets = []
test_probs = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        test_preds.extend(preds.cpu().numpy())
        test_targets.extend(y_batch.numpy())
        test_probs.extend(probs.cpu().numpy())

test_acc = accuracy_score(test_targets, test_preds)
precision, recall, f1, _ = precision_recall_fscore_support(
    test_targets, test_preds, average='weighted'
)
cm = confusion_matrix(test_targets, test_preds)

results = {
    'test_accuracy': float(test_acc),
    'test_precision_weighted': float(precision),
    'test_recall_weighted': float(recall),
    'test_f1_weighted': float(f1),
    'confusion_matrix': cm.tolist(),
    'n_classes': N_CLASSES,
}

with open(os.path.join(REPORTS_DIR, 'test_results.json'), 'w') as f:
    json.dump(results, f, indent=2)

np.save(os.path.join(REPORTS_DIR, 'test_probs.npy'), np.array(test_probs))
np.save(os.path.join(REPORTS_DIR, 'test_targets.npy'), np.array(test_targets))
np.save(os.path.join(REPORTS_DIR, 'test_preds.npy'), np.array(test_preds))

print(f"\nTest Results:")
print(f"  Accuracy:  {test_acc:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"\nConfusion Matrix:")
print(cm)

writer.close()
