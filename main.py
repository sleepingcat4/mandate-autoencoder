import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import os
from model import VQE_AutoEncoder
from dataset import cifar10_dataset
from train import vqemaautoencoder_train
import torch
import numpy as np

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    batch_size = 256
    num_training_updates = 15000
    learning_rate = 1e-3

    train_loader, _ = cifar10_dataset(batch_size=batch_size)
    train_set = train_loader.dataset
    data_variance = np.var(train_set.data / 255.0)

    num_hiddens = 128
    num_residual_hiddens = 32
    num_residual_layers = 2
    embedding_dim = 64
    num_embeddings = 512
    commitment_cost = 0.25
    decay = 0.99

    model = VQE_AutoEncoder(num_hiddens, num_residual_layers, num_residual_hiddens,
                            num_embeddings, embedding_dim, commitment_cost, decay)

    vqemaautoencoder_train(model, train_loader, data_variance, num_training_updates, learning_rate, device)

#if __name__ == "__main__":
#    main()


def setup_ddp(rank, world_size):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup_ddp():
    """Cleanup distributed training"""
    dist.destroy_process_group()

def vqemaautoencoder_train_ddp(rank, world_size, model, training_loader, data_variance, 
                              num_training_updates=15000, learning_rate=1e-3):
    """Distributed version of vqemaautoencoder_train"""
    setup_ddp(rank, world_size)
    
    # Move model to current device and wrap with DDP
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])
    
    # Use distributed sampler
    sampler = DistributedSampler(training_loader.dataset, num_replicas=world_size, rank=rank)
    ddp_loader = torch.utils.data.DataLoader(
        training_loader.dataset, 
        batch_size=training_loader.batch_size, 
        sampler=sampler,
        num_workers=training_loader.num_workers,
        pin_memory=training_loader.pin_memory
    )
    
    # Call original training function
    results = vqemaautoencoder_train(model, ddp_loader, data_variance, num_training_updates, learning_rate, f"cuda:{rank}")
    
    cleanup_ddp()
    return results

def main_multi_gpu():
    """Multi-GPU version of main function"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    batch_size = 256
    num_training_updates = 15000
    learning_rate = 1e-3

    train_loader, _ = cifar10_dataset(batch_size=batch_size)
    train_set = train_loader.dataset
    data_variance = np.var(train_set.data / 255.0)

    num_hiddens = 128
    num_residual_hiddens = 32
    num_residual_layers = 2
    embedding_dim = 64
    num_embeddings = 512
    commitment_cost = 0.25
    decay = 0.99

    model = VQE_AutoEncoder(num_hiddens, num_residual_layers, num_residual_hiddens,
                            num_embeddings, embedding_dim, commitment_cost, decay)

    world_size = torch.cuda.device_count()
    
    if world_size <= 1:
        print("Single GPU training detected")
        vqemaautoencoder_train(model, train_loader, data_variance, num_training_updates, learning_rate, device)
    else:
        print(f"Multi-GPU training detected: {world_size} GPUs")
        mp.spawn(
            vqemaautoencoder_train_ddp,
            args=(world_size, model, train_loader, data_variance, num_training_updates, learning_rate),
            nprocs=world_size,
            join=True
        )

# Modify the entry point to support multiple Gpus
if __name__ == "__main__":
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print("Multi-gpu training mode")
        main_multi_gpu()
    else:
        print("Single GPU training mode")
        main()


