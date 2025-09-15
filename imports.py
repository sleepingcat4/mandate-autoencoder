from einops import rearrange
from torchvision import datasets, transforms 
import torch 
from torch import optim, nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from torch.utils.data import  TensorDataset
from torch.utils.tensorboard import SummaryWriter
import datetime