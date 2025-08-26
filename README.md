#### Mandate Autoencoder
![autoencoder image](auto.png)
*results from our trained autoencoder*

Introducing a high-level python wrapper to train and perform inference a linear autoencoder. There are different types of autoencoder and most popular tutorials focus on ConvNet Autoencoder including UToronto (https://www.cs.toronto.edu/~lczhang/360/lec/w05/autoencoder.html)

Linear or original Dense network based autoencoder is the primary autoencoder which uses the fundamental principle of Neural Networks and compress an image and decompress it to keep only the high-level features. We have made this repo to have it customizable and train a network with minimum effort. 

##### How to use it?
Download this repo and go inside it. Then 
Basic Autoencoder Usage

```Python 
from model import AutoEncoder, Sparse_Autoencoder
from dataset import mnist_dataset
from torch import nn, optim
import torch
from train import train_model
from torch.nn.parallel import DataParallel
import time
from datetime import datetim

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f" start time: {total_start_str}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

train_start_time = time.time()
print("start training")
train_loader = mnist_dataset(batch_size=32)

model = AutoEncoder(input_dim=28*28, latent_dim=9)

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"multipule GPU: {torch.cuda.device_count()}个GPU")
    model = DataParallel(model)
else:
    print("single GPU")

model = model.to(device)
loss_fn = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-8)
epochs = 20

train_model(model, train_loader, loss_fn, optimizer, epochs, device)

train_end_time = time.time()
train_duration = train_end_time - train_start_time

print("=" * 40)
print("train finished!")
print("=" * 40)
print(f"train time: {train_duration:.2f}s")
print(f": {train_duration/60:.2f}min")
if torch.cuda.is_available():
    print(f"GPU used: Yes")
    print(f"max GPU allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU used: No")
print("=" * 40)
```

Perform inference 
```Python
from model import AutoEncoder, Sparse_Autoencoder
from dataset import mnist_dataset
from inference import load_model, infer_and_visualize
import torch
from torch.nn.parallel import DataParallel
import time
from datetime import datetime

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f" start time: {total_start_str}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)
infer_start_time = time.time()

print("start Inference")
test_loader = mnist_dataset(batch_size=32, train=False)

model_class = AutoEncoder
model_path = "AutoEncoder.pth"
model_kwargs = dict(input_dim=28*28, latent_dim=9)

model = load_model(model_class, model_path, device, **model_kwargs)
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    model = DataParallel(model)

infer_and_visualize(model, test_loader, device)
infer_end_time = time.time()
infer_duration = infer_end_time - infer_start_time

total_end_time = time.time()
total_duration = total_end_time - total_start_time

print("=" * 60)
print("finished")
print("=" * 60)
print(f"Inference: {infer_duration:.2f}s")
print(f"total time: {total_duration:.2f}s ({total_duration/60:.2f}min)")
print(f"device: {device}")
if torch.cuda.is_available():
    print(f"GPU: Yes")
    print(f"GPU_allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU: No")
print("=" * 60)
````
Sparse_Autoencoder Usage
````python
from torch.nn.parallel import DataParallel
from model import Sparse_Autoencoder_Fixed
from dataset import mnist_dataset
from torch import nn, optim
import torch
from train import train_sparse_autoencoder
import time
from datetime import datetime

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

train_start_time = time.time()

print("start training")
train_loader = mnist_dataset(batch_size=32)

model = Sparse_Autoencoder_Fixed(input_dim=784, hidden_dim=128, sparsity_level=0.05, lambda_sparse=1e-3)

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"multipule GPU: {torch.cuda.device_count()}个GPU")
    model = DataParallel(model)
else:
    print("single GPU")

model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-8)
epochs = 20

train_sparse_autoencoder(model, train_loader, optimizer, epochs, device)

train_end_time = time.time()
train_duration = train_end_time - train_start_time

print("=" * 40)
print("train finished!")
print("=" * 40)
print(f"train time: {train_duration:.2f}s")
print(f": {train_duration/60:.2f}min")
if torch.cuda.is_available():
    print(f"GPU used: Yes")
    print(f"max GPU allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU used: No")
print("=" * 40)
````
````
from torch.nn.parallel import DataParallel
from model import Sparse_Autoencoder_Fixed
from dataset import mnist_dataset
from inference import load_model, infer_and_visualize
import torch
import time
from datetime import datetime

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

infer_start_time = time.time()

print("start Inference")
test_loader = mnist_dataset(batch_size=32, train=False)
model_class = Sparse_Autoencoder_Fixed  
model_path = "sparse_autoencoder.pth"
model_kwargs = dict(input_dim=784, hidden_dim=128, sparsity_level=0.05, lambda_sparse=1e-3)

model = load_model(model_class, model_path, device, **model_kwargs)

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    model = DataParallel(model)
model = model.to(device)
infer_and_visualize(model, test_loader, device)

infer_end_time = time.time()
infer_duration = infer_end_time - infer_start_time

total_end_time = time.time()
total_duration = total_end_time - total_start_time

print("=" * 60)
print("finished")
print("=" * 60)
print(f"Inference: {infer_duration:.2f}s")
print(f"total time: {total_duration:.2f}s ({total_duration/60:.2f}min)")
print(f"device: {device}")
if torch.cuda.is_available():
    print(f"GPU: Yes")
    print(f"GPU_allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU: No")
print("=" * 60)
````
Convolutional Autoencoder Usage
```Python
from model import AutoEncoder, Sparse_Autoencoder,VAE,Conv_Autoencoder
from dataset import mnist_dataset
from torch import nn, optim
import torch
from train import train_model
from torch.nn.parallel import DataParallel
import time
from datetime import datetime
total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

train_start_time = time.time()

print("start training")
train_loader = mnist_dataset(batch_size=32)

model = Conv_Autoencoder(input_dim=784, latent_dim=32).to(device)

if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"multipule GPU: {torch.cuda.device_count()}个GPU")
    model = DataParallel(model) 
else:
    print("single GPU")
loss_fn = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-8)
epochs = 20

train_model(model, loader,loss_fn,optimizer, epochs, device)
train_end_time = time.time()
train_duration = train_end_time - train_start_time

print("=" * 40)
print("train finished!")
print("=" * 40)
print(f"train time: {train_duration:.2f}s")
print(f": {train_duration/60:.2f}min")
if torch.cuda.is_available():
    print(f"GPU used: Yes")
    print(f"max GPU allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU used: No")
print("=" * 40)
````
````python
from model import AutoEncoder, Sparse_Autoencoder,VAE,Conv_Autoencoder
from dataset import mnist_dataset
from inference import load_model, infer_and_visualize
import torch
from torch.nn.parallel import DataParallel
import time
from datetime import datetime

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

infer_start_time = time.time()

print("start Inference")
test_loader = mnist_dataset(batch_size=32, train=False)

model_class = Conv_Autoencoder
model_path = "Conv_Autoencoder.pth"
model_kwargs = dict(input_dim=784, latent_dim=32)

model = load_model(model_class, model_path, device, **model_kwargs)
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    model = DataParallel(model)
model = model.to(device)
infer_and_visualize(model, test_loader, device)

infer_end_time = time.time()
infer_duration = infer_end_time - infer_start_time

total_end_time = time.time()
total_duration = total_end_time - total_start_time

print("=" * 60)
print("finished")
print("=" * 60)
print(f"Inference: {infer_duration:.2f}s")
print(f"total time: {total_duration:.2f}s ({total_duration/60:.2f}min)")
print(f"device: {device}")
if torch.cuda.is_available():
    print(f"GPU: Yes")
    print(f"GPU_allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU: No")
print("=" * 60)
````
Variational Autoencoder (VAE) Usage
````python
from torch.nn.parallel import DataParallel
from model import VAE
from dataset import mnist_dataset
from torch import nn, optim
import torch
from train import train_model
import time
from datetime import datetime

total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

train_start_time = time.time()

print("start training")
train_loader  = mnist_dataset(batch_size=32)

model = VAE(input_dim=784, latent_dim=64, beta=8.0).to(device)
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"multipule GPU: {torch.cuda.device_count()}GPU")
    model = DataParallel(model)  
else:
    print("single GPU")

model = model.to(device)

if hasattr(model, 'module'):
    loss_fn = model.module.calculate_loss
else:
    loss_fn = model.calculate_loss

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
epochs = 20
train_model(model, train_loader, loss_fn, optimizer, epochs, device)
train_end_time = time.time()
train_duration = train_end_time - train_start_time

print("=" * 40)
print("train finished!")
print("=" * 40)
print(f"train time: {train_duration:.2f}s")
print(f": {train_duration/60:.2f}min")
if torch.cuda.is_available():
    print(f"GPU used: Yes")
    print(f"max GPU allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU used: No")
print("=" * 40)
````
````python
from torch.nn.parallel import DataParallel
import time
from datetime import datetime
from model import VAE
from dataset import mnist_dataset
from inference import load_model, infer_and_visualize
import torch
total_start_time = time.time()
total_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f" start time: {total_start_str}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU properties: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
print("=" * 60)

infer_start_time = time.time()

print("start Inference")
test_loader  = mnist_dataset(batch_size=32, train=False)

model_class = VAE
model_path = "vae.pth"
model_kwargs = dict(input_dim=784, latent_dim=64)

model = load_model(model_class, model_path, device, **model_kwargs)
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    model = DataParallel(model)

infer_and_visualize(model, test_loader, device)
infer_end_time = time.time()
infer_duration = infer_end_time - infer_start_time

total_end_time = time.time()
total_duration = total_end_time - total_start_time

print("=" * 60)
print("finished")
print("=" * 60)
print(f"Inference: {infer_duration:.2f}s")
print(f"total time: {total_duration:.2f}s ({total_duration/60:.2f}min)")
print(f"device: {device}")
if torch.cuda.is_available():
    print(f"GPU: Yes")
    print(f"GPU_allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
else:
    print(f"GPU: No")
print("=" * 60)
````

#### Trained model
We also provide our trained models in the model folder called **autoencoder.pth** and sparse_autoencoder.pth

## Upcoming Autoencoder Enhancements

- [x] Include Sparse Autoencoder
- [x] Include Variational Autoencoder (VAE)
- [x] Include Convolutional Autoencoder
- [x] Refactor into high-level wrapper / framework
- [ ] Increase architectural difficulty and depth
- [x] Add multi-GPU training support
- [ ] Extend to Denoising Autoencoder
- [ ] Add segmentation capabilities
- [ ] Support text input (e.g., embeddings)
- [ ] Support video input (e.g., 3D Conv or CNN+RNN)

