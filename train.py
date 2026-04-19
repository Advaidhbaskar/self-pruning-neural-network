import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.network import PrunableNet
from utils import plot_gates 

def train(lambda_sparse=1e-4, epochs=5):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=128)

    model = PrunableNet().to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            outputs = model(x)

            cls_loss = criterion(outputs, y)
            sparse_loss = model.get_sparsity_loss() / 1e3

            loss = cls_loss + lambda_sparse * sparse_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    return model, test_loader


def evaluate(model, test_loader):
    device = next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)

            _, predicted = torch.max(outputs, 1)

            total += y.size(0)
            correct += (predicted == y).sum().item()

    return 100 * correct / total


def compute_sparsity(model, threshold=0.1):
    total = 0
    zero = 0

    for module in model.modules():
        if module.__class__.__name__ == "PrunableLinear":
            gates = torch.sigmoid(module.gate_scores)

            total += gates.numel()
            zero += (gates < threshold).sum().item()

    return 100 * zero / total


if __name__ == "__main__":
    lambdas = [0.0005, 0.001, 0.005]
    results = []

    for lam in lambdas:
        print(f"\nTraining with lambda = {lam}")
        
        model, test_loader = train(lambda_sparse=lam, epochs=15)
        
        acc = evaluate(model, test_loader)
        sparsity = compute_sparsity(model)

        
        plot_gates(model)

        results.append((lam, acc, sparsity))

        print(f"Lambda: {lam}, Accuracy: {acc:.2f}%, Sparsity: {sparsity:.2f}%")

    print("\nFinal Summary:")
    for lam, acc, sparsity in results:
        print(f"Lambda: {lam} | Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")