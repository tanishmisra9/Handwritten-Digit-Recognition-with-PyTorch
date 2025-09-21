import torch

# learns from data (training) and how its performance is measured (testing)

# Creating the Dataset Training Mode

# train() loops through the training dataset once per epoch
# and updates the model's weights to minimize the error in its predictions.
def train(epoch, model, loaders, optimizer, loss_function, device):

    model.train() # enable train mode

    # Loop over the training data in batches
    for idx, (data, target) in enumerate(loaders['train']):
        # move the data and target labels to the device
        data, target = data.to(device), target.to(device)
        
        # zero the gradients. In PyTorch, gradients from previous
        # batches accumulate, so we need to clear them before a new batch
        optimizer.zero_grad() 
        output = model(data) 

        # calculates how "wrong" the prediction is
        # by comparing it to the actual target
        loss = loss_function(output, target)
        loss.backward()

        # optimizer updates the model's weights
        optimizer.step()
        if idx % 20 == 0:
            print(f"Train Epoch: {epoch} [{idx * len(data)} / {len(loaders['train'].dataset)} ({100 * idx / len(loaders['train']):0f}%)]\t{loss.item():.6f}")

# Creating the Dataset Testing Mode

# does not update any of the model's weights
def test(model, loaders, loss_function, device):
    model.eval() # enable evaluation mode
    test_loss = 0
    correct = 0

    # torch.no_grad() tells PyTorch not to calculate gradients
    # saves memory & speeds up computation since we're not training
    with torch.no_grad():
        for data, target in loaders['test']:
            data, target = data.to(device), target.to(device)
            output = model(data) # prediction
            test_loss += loss_function(output, target).item()

            # argmax finds the index of the highest probability
            # that corresponds to the digit (0-9) the model chose
            pred = output.argmax(dim=1, keepdim=True)

            correct += pred.eq(target.view_as(pred)).sum().item()
    
    test_loss /= len(loaders['test'].dataset) # average loss
    print(f"\nTest set: Average loss: {test_loss: 0.4f}, Accuracy {correct}/{len(loaders['test'].dataset)}  ({100 * correct / len(loaders['test'].dataset):.0f}%\n)")