from einops import rearrange
import torch
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from model import VGG19FeatureExtractor 
def train_model(model, loader, loss_fn, optimizer, epochs, device):
    model.to(device)
    model.train()
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        for images, _ in loader:
            images = rearrange(images, 'b c h w -> b (c h w)').to(device)

            output = model(images)
            loss = loss_fn(output, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(loader):.6f}")

    torch.save(model.state_dict(), f"{model.__class__.__name__}.pth")
    print(f"Model saved as {model.__class__.__name__}.pth")

    return losses

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

def vqemaautoencoder_train(model, training_loader, data_variance, num_training_updates=15000, 
                           learning_rate=1e-3, device="cuda"):

    model = model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, amsgrad=False)

    train_res_recon_error = []
    train_res_perplexity = []

    for i in range(num_training_updates):
        data, _ = next(iter(training_loader))
        data = data.to(device)

        optimizer.zero_grad()
        vq_loss, data_recon, perplexity = model(data)

        recon_error = F.mse_loss(data_recon, data) / data_variance
        loss = recon_error + vq_loss
        loss.backward()
        optimizer.step()

        train_res_recon_error.append(recon_error.item())
        train_res_perplexity.append(perplexity.item())

        if (i + 1) % 100 == 0:
            print(f"{i+1} iterations")
            print(f"recon_error: {np.mean(train_res_recon_error[-100:]):.3f}")
            print(f"perplexity: {np.mean(train_res_perplexity[-100:]):.3f}\n")

    torch.save(model.state_dict(), "vqema_autoencoder.pth")
    return train_res_recon_error, train_res_perplexity


def raise_perceptual_loss_train(model, train_loader, val_loader, epochs, device, checkpoint_path="./model_checkpoint.pt"):
    vgg_model = VGG19FeatureExtractor()
    for param in vgg_model.parameters():
        param.requires_grad = False
    vgg_model.eval()
    vgg_model.to(device)
    
    def perceptual_loss(y_true, y_pred):
        with torch.no_grad():
            y_true_features = vgg_model(y_true)
        y_pred_features = vgg_model(y_pred)
        return F.mse_loss(y_pred_features, y_true_features)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = perceptual_loss
    
    best_val_loss = float('inf')
    patience = 5
    counter = 0
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3, min_lr=1e-4)
    
    model.to(device)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(batch_x, outputs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, _ in val_loader:
                batch_x = batch_x.to(device)
                outputs = model(batch_x)
                loss = criterion(batch_x, outputs)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            torch.save(model.state_dict(), checkpoint_path)
            best_val_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                model.load_state_dict(torch.load(checkpoint_path))
                break
    
    return model