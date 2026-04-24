import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import math
import os

# ---------------------------------------------------------
# Part 1: The "Prunable" Linear Layer
# ---------------------------------------------------------
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores tensor, exactly same shape as weight tensor
        # This will be transformed to [0, 1] via Sigmoid
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights and biases similarly to nn.Linear
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate scores to a positive value so that sigmoid(gate_scores) 
        # is close to 1.0 initially. This means all connections are active at the start.
        nn.init.constant_(self.gate_scores, 2.0) 

    def forward(self, x):
        # 1. Apply Sigmoid to turn gate_scores into gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # 2. Element-wise multiplication to get pruned weights
        pruned_weights = self.weight * gates
        
        # 3. Perform standard linear operation
        return F.linear(x, pruned_weights, self.bias)

# ---------------------------------------------------------
# Part 2: Neural Network Definition with Prunable Layers
# ---------------------------------------------------------
class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()
        # CIFAR-10 images are 3x32x32 = 3072 input features
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10) # 10 output classes

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_sparsity_loss(model):
    """
    Calculates the L1 norm of all gate values (after sigmoid) in the model.
    """
    l1_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # The gates are always positive after sigmoid, so L1 norm is just the sum
            gates = torch.sigmoid(module.gate_scores)
            l1_loss += torch.sum(gates)
    return l1_loss

def calculate_sparsity_level(model, threshold=1e-2):
    """
    Calculates the percentage of weights whose corresponding gate value is below the threshold.
    """
    total_weights = 0
    pruned_weights = 0
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_weights += gates.numel()
                pruned_weights += torch.sum(gates < threshold).item()
                
    if total_weights == 0:
        return 0.0
    return (pruned_weights / total_weights) * 100.0

# ---------------------------------------------------------
# Part 3: Training and Evaluation
# ---------------------------------------------------------
def train_and_evaluate(lambda_val, epochs=5, device='cpu'):
    print(f"\n--- Training with Lambda (Sparsity Penalty) = {lambda_val} ---")
    
    # 1. Data Preparation
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=1000, shuffle=False, num_workers=0)
    
    # 2. Model, Loss, and Optimizer
    model = SelfPruningNet().to(device)
    criterion_classification = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 3. Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            
            # Calculate Total Loss
            cls_loss = criterion_classification(outputs, labels)
            sparsity_loss = calculate_sparsity_loss(model)
            
            total_loss = cls_loss + lambda_val * sparsity_loss
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(trainloader):.4f}")
        
    # 4. Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_accuracy = 100 * correct / total
    sparsity_level = calculate_sparsity_level(model)
    
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"Sparsity Level: {sparsity_level:.2f}%")
    
    # Return all gate values for plotting later
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).flatten().cpu().numpy()
                all_gates.extend(gates)
                
    return test_accuracy, sparsity_level, all_gates

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Run experiments with different lambda values
    lambdas = [0.0, 1e-5, 1e-4, 5e-4]
    results = []
    best_lambda_gates = None
    best_lambda = 5e-4 # We'll plot the highest sparsity one for demonstration
    
    for l in lambdas:
        acc, sparsity, gates = train_and_evaluate(l, epochs=5, device=device) # using 5 epochs for speed
        results.append((l, acc, sparsity))
        if l == best_lambda:
            best_lambda_gates = gates
            
    # Print Markdown Table
    print("\n### Results Summary")
    print("| Lambda | Test Accuracy (%) | Sparsity Level (%) |")
    print("|--------|-------------------|--------------------|")
    for l, acc, sparsity in results:
        print(f"| {l} | {acc:.2f} | {sparsity:.2f} |")
        
    # Plot distribution of gate values for the best model
    if best_lambda_gates is not None:
        plt.figure(figsize=(10, 6))
        plt.hist(best_lambda_gates, bins=50, alpha=0.75, color='blue', edgecolor='black')
        plt.title(f'Distribution of Final Gate Values (Lambda = {best_lambda})')
        plt.xlabel('Gate Value (Sigmoid Output)')
        plt.ylabel('Frequency')
        plt.yscale('log') # Use log scale to better see the distribution
        plt.grid(True, alpha=0.3)
        plt.savefig('gate_distribution.png')
        print(f"\nPlot saved as 'gate_distribution.png'")
