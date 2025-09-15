import torch
import matplotlib.pyplot as plt
from einops import rearrange
import numpy as np
from skimage.metrics import mean_squared_error as mse, peak_signal_noise_ratio as psnr, structural_similarity as ssim
import json
import random

def load_model(model_class, model_path, device, **model_kwargs):
    model = model_class(**model_kwargs).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def infer_and_visualize(model, loader, device, num_images=10):
    dataiter = iter(loader)
    images, _ = next(dataiter)
    images = images.view(images.size(0), -1).to(device)

    with torch.no_grad():
        reconstructed = model(images)

    images = images.view(-1, 1, 28, 28).cpu()
    reconstructed = reconstructed.view(-1, 1, 28, 28).cpu()

    fig, axes = plt.subplots(2, num_images, figsize=(num_images*1.5, 3))
    for i in range(num_images):
        axes[0, i].imshow(images[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
    axes[0, 0].set_ylabel('Input')
    axes[1, 0].set_ylabel('Reconstructed')
    plt.tight_layout()
    plt.show()


def evaluate_perceptual_autoencoder(model, test_loader, device):
    model.eval()
    decoded_imgs = []
    original_imgs = []
    
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            decoded_imgs.append(output.cpu())
            original_imgs.append(batch_x.cpu())
    
    decoded_imgs = torch.cat(decoded_imgs, dim=0).numpy()
    original_imgs = torch.cat(original_imgs, dim=0).numpy()
    
    # Calculate metrics
    mae_values = [mse(original_imgs[i], decoded_imgs[i]) for i in range(len(original_imgs))]
    average_mae = np.mean(mae_values)
    
    psnr_values = [psnr(original_imgs[i], decoded_imgs[i]) for i in range(len(original_imgs))]
    average_psnr = np.mean(psnr_values)
    
    ssim_values = [ssim(original_imgs[i], decoded_imgs[i], win_size=3, data_range=1.0, channel_axis=0) 
                  for i in range(len(original_imgs))]
    average_ssim = np.mean(ssim_values)
    
    print(f'Average MAE: {average_mae:.4f}')
    print(f'Average PSNR: {average_psnr:.2f}')
    print(f'Average SSIM: {average_ssim:.4f}')
    
    return average_mae, average_psnr, average_ssim

def visualize_perceptual_reconstructions(model, test_loader, device, num_images=5):
    model.eval()
    dataiter = iter(test_loader)
    images, _ = next(dataiter)
    images = images[:num_images].to(device)
    
    with torch.no_grad():
        reconstructed = model(images)
    
    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()
    
    fig, axes = plt.subplots(2, num_images, figsize=(num_images*2, 4))
    for i in range(num_images):
        axes[0, i].imshow(images[i].transpose(1, 2, 0))
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')
        
        axes[1, i].imshow(reconstructed[i].transpose(1, 2, 0))
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    

def export_model_to_json(model, output_path="autoencoder.json", input_shape=(1, 3, 32, 32)):
    def model_to_json(model, input_shape):
        layers = []
        for name, module in model.named_modules():
            if name == "":
                continue
            layers.append({
                "name": name,
                "type": module.__class__.__name__,
                "params": sum(p.numel() for p in module.parameters())
            })
        return layers
    
    json_layers = model_to_json(model, input_shape)
    with open(output_path, "w") as f:
        json.dump(json_layers, f, indent=2)
    print(f"Model structure exported to {output_path}")
    
    

def set_random_seed(seed=42):
    # Python
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    
    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False