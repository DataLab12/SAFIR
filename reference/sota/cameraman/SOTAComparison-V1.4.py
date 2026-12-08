#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# -*- coding: utf-8 -*-
"""
Comprehensive Comparison: WIRE vs NeRF vs CNN-based Adaptive SIREN vs MLP vs CNN
All models use identical network architectures for fair comparison
"""

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import os

from PIL import Image
from torchvision.transforms import Resize, Compose, ToTensor, Normalize
import numpy as np
import skimage
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

import time
from collections import OrderedDict
import math

def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors, indexing='ij'), dim=-1)
    mgrid = mgrid.reshape(-1, dim)
    return mgrid

def count_parameters(model):
    """Count the total number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def calculate_flops(model, model_input, model_name):
    """Calculate FLOPs for a single forward pass"""
    model.eval()
    
    # Simple FLOPs calculation based on model architecture
    flops = 0
    input_size = model_input.numel()  # Number of input elements
    
    with torch.no_grad():
        if "CNN-Adaptive SIREN" in model_name:
            # CNN-Adaptive SIREN FLOPs calculation
            # Omega network (CNN part)
            omega_net = model.omega_network
            H, W = 256, 256
            
            # CNN FLOPs calculation
            current_size = H * W * 2  # Input channels = 2
            for layer in omega_net.cnn:
                if isinstance(layer, torch.nn.Conv2d):
                    out_channels = layer.out_channels
                    kernel_size = layer.kernel_size[0] * layer.kernel_size[1]
                    flops += current_size * out_channels * kernel_size
                    current_size = H * W * out_channels
            
            # SIREN layers FLOPs
            prev_features = 2  # input coordinates
            for layer in model.layers:
                if isinstance(layer, AdaptiveSineLayer):
                    curr_features = layer.linear.out_features
                    flops += input_size * prev_features * curr_features  # Linear
                    flops += input_size * curr_features  # Sin activation
                    prev_features = curr_features
                elif isinstance(layer, torch.nn.Linear):
                    curr_features = layer.out_features
                    flops += input_size * prev_features * curr_features
                    prev_features = curr_features
                    
        elif "INCODE" in model_name:
            # INCODE FLOPs calculation
            # Task encoder (CNN part)
            H, W = 256, 256
            encoder_flops = 0
            
            # Approximate CNN encoder FLOPs
            # Conv layers: 7x7 conv + 3x3 convs + adaptive pooling + linear
            encoder_flops += H * W * 1 * 64 * 7 * 7  # First conv
            encoder_flops += (H//2) * (W//2) * 64 * 128 * 3 * 3  # Second conv
            encoder_flops += (H//4) * (W//4) * 128 * 256 * 3 * 3  # Third conv
            encoder_flops += (H//8) * (W//8) * 256 * 512 * 3 * 3  # Fourth conv
            encoder_flops += 512 * 64  # Final linear
            
            # Harmonizer network FLOPs
            harmonizer_flops = 64 * 64 + 64 * 32 + 32 * 4  # 3-layer MLP
            
            # Composer network FLOPs
            prev_features = 2
            for layer in model.composer.layers:
                curr_features = layer.out_features
                flops += input_size * prev_features * curr_features  # Linear
                if hasattr(layer, 'weight'):  # Not final layer or not outermost_linear
                    flops += input_size * curr_features * 4  # Adaptive sin activation (a*sin(b*w0*x+c)+d)
                prev_features = curr_features
            
            flops += encoder_flops + harmonizer_flops
                    
        elif "WIRE" in model_name:
            # WIRE FLOPs calculation
            prev_features = 2
            for layer in model.layers:
                if isinstance(layer, WaveletLayer):
                    curr_features = layer.linear.out_features
                    # Linear transformation
                    flops += input_size * prev_features * curr_features
                    # Wavelet transform (approximate)
                    scales = layer.wavelet_scales
                    flops += input_size * scales * curr_features * 10  # Approximate wavelet ops
                    prev_features = curr_features
                elif isinstance(layer, torch.nn.Linear):
                    curr_features = layer.out_features
                    flops += input_size * prev_features * curr_features
                    prev_features = curr_features
                    
        elif "NeRF" in model_name:
            # NeRF FLOPs calculation
            # Positional encoding
            encoded_dim = model.pos_encoding.out_dim
            flops += input_size * encoded_dim * 2  # Sin and cos operations
            
            prev_features = encoded_dim
            for layer in model.layers:
                curr_features = layer.out_features
                flops += input_size * prev_features * curr_features
                prev_features = curr_features
                
        elif "CNN" == model_name:
            # CNN FLOPs calculation
            H, W = 256, 256
            
            # Coordinate projection
            flops += input_size * 2 * model.hidden_features
            
            # Conv layers
            current_size = H * W * model.hidden_features
            for layer in model.conv_layers:
                if isinstance(layer, torch.nn.Conv2d):
                    in_channels = layer.in_channels
                    out_channels = layer.out_channels
                    kernel_size = layer.kernel_size[0] * layer.kernel_size[1]
                    flops += current_size * kernel_size * out_channels // in_channels
                elif isinstance(layer, ResidualBlock):
                    # Approximate FLOPs for residual block
                    channels = model.hidden_features
                    flops += H * W * channels * 9 * 2  # Two 3x3 convs
            
            # Output conv
            flops += H * W * model.hidden_features * model.out_features
            
        elif "MLP" == model_name:
            # MLP FLOPs calculation
            prev_features = 2
            for layer in model.layers:
                if isinstance(layer, torch.nn.Linear):
                    curr_features = layer.out_features
                    flops += input_size * prev_features * curr_features
                    prev_features = curr_features
    
    model.train()
    return flops

def format_flops(flops):
    """Format FLOPs in human readable format"""
    if flops >= 1e12:
        return f"{flops / 1e12:.2f} TFLOPs"
    elif flops >= 1e9:
        return f"{flops / 1e9:.2f} GFLOPs"
    elif flops >= 1e6:
        return f"{flops / 1e6:.2f} MFLOPs"
    elif flops >= 1e3:
        return f"{flops / 1e3:.2f} KFLOPs"
    else:
        return f"{flops:.0f} FLOPs"

def get_cameraman_tensor(sidelength):
    img = Image.fromarray(skimage.data.camera())
    transform = Compose([
        Resize(sidelength),
        ToTensor(),
        Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))
    ])
    img = transform(img)
    return img

class ImageFitting(Dataset):
    def __init__(self, sidelength):
        super().__init__()
        img = get_cameraman_tensor(sidelength)
        self.pixels = img.permute(1, 2, 0).view(-1, 1)
        self.coords = get_mgrid(sidelength, 2)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        if idx > 0: raise IndexError
        return self.coords, self.pixels

# =============================================================================
# 1. CNN-BASED ADAPTIVE SIREN (from your original code)
# =============================================================================

class OmegaNetwork(nn.Module):
    """CNN-based OmegaNetwork that properly handles coordinates"""
    def __init__(self, in_features, hidden_features=64, hidden_layers=2, 
                 min_omega=1.0, max_omega=100.0, image_size=256):
        super().__init__()
        self.min_omega = min_omega
        self.max_omega = max_omega
        self.image_size = image_size
        self.in_features = in_features
        
        # CNN layers
        layers = []
        current_channels = in_features
        
        # Build CNN layers
        for i in range(hidden_layers):
            if i == 0:
                layers.append(nn.Conv2d(current_channels, hidden_features//2, kernel_size=3, padding=1))
                layers.append(nn.ReLU())
                current_channels = hidden_features//2
            else:
                layers.append(nn.Conv2d(current_channels, hidden_features//4, kernel_size=3, padding=1))
                layers.append(nn.ReLU())
                current_channels = hidden_features//4
        
        # Final 1x1 convolution
        layers.append(nn.Conv2d(current_channels, 1, kernel_size=1))
        layers.append(nn.Sigmoid())
        
        self.cnn = nn.ModuleList(layers)
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, coords):
        # Reshape coordinates to spatial grid
        H, W = self.image_size, self.image_size
        coords_grid = coords.view(H, W, self.in_features)
        x = coords_grid.permute(2, 0, 1).unsqueeze(0)
        
        # Process through CNN layers
        for layer in self.cnn:
            x = layer(x)
        
        # Convert back to flat format
        omega_flat = x.squeeze().view(-1, 1)
        omega = self.min_omega + omega_flat * (self.max_omega - self.min_omega)
        return omega

class AdaptiveSineLayer(nn.Module):
    """Modified SineLayer that accepts coordinate-dependent omega_0 values"""
    def __init__(self, in_features, out_features, bias=True, is_first=False):
        super().__init__()
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / 30.0,
                                           np.sqrt(6 / self.in_features) / 30.0)

    def forward(self, input_coords, omega_0):
        """Forward pass with adaptive omega_0"""
        linear_output = self.linear(input_coords)
        return torch.sin(omega_0 * linear_output)

class AdaptiveSiren(nn.Module):
    """SIREN with adaptive omega_0 values predicted by a CNN network"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 outermost_linear=False, omega_network_params=None):
        super().__init__()
        
        # Initialize omega prediction network
        if omega_network_params is None:
            omega_network_params = {
                'hidden_features': 64,
                'hidden_layers': 2,
                'min_omega': 1.0,
                'max_omega': 100.0,
                'image_size': 256
            }
        
        self.omega_network = OmegaNetwork(in_features, **omega_network_params)
        
        # Build the main SIREN network with adaptive sine layers
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(AdaptiveSineLayer(in_features, hidden_features, is_first=True))
        
        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(AdaptiveSineLayer(hidden_features, hidden_features, is_first=False))
        
        # Output layer
        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)
            with torch.no_grad():
                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / 30.0,
                                            np.sqrt(6 / hidden_features) / 30.0)
            self.layers.append(final_linear)
        else:
            self.layers.append(AdaptiveSineLayer(hidden_features, out_features, is_first=False))
        
        self.outermost_linear = outermost_linear

    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        
        # Predict omega_0 values for each coordinate
        omega_values = self.omega_network(coords)
        
        x = coords
        for i, layer in enumerate(self.layers):
            if isinstance(layer, AdaptiveSineLayer):
                x = layer(x, omega_values)
            else:  # Linear layer (final layer if outermost_linear=True)
                x = layer(x)
        
        return x, coords, omega_values

# =============================================================================
# 2. WIRE IMPLEMENTATION
# =============================================================================

class WaveletLayer(nn.Module):
    """Wavelet-based implicit layer using Daubechies wavelets"""
    def __init__(self, in_features, out_features, wavelet_scales=4, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.wavelet_scales = wavelet_scales
        
        # Linear transformation
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
        # Wavelet coefficients (learnable)
        self.wavelet_weights = nn.Parameter(torch.randn(wavelet_scales, out_features))
        
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            # Initialize linear layer
            nn.init.xavier_uniform_(self.linear.weight)
            if self.linear.bias is not None:
                nn.init.zeros_(self.linear.bias)
            
            # Initialize wavelet weights
            nn.init.normal_(self.wavelet_weights, std=0.1)
    
    def wavelet_transform(self, x):
        """Apply multi-scale wavelet transform"""
        batch_size = x.shape[0]
        wavelet_features = []
        
        for scale in range(self.wavelet_scales):
            # Simple approximation of wavelet basis functions
            freq = 2 ** scale
            phase_shift = scale * np.pi / 4
            
            # Create wavelet-like features using sine and cosine
            wavelet_cos = torch.cos(freq * x.sum(dim=-1, keepdim=True) + phase_shift)
            wavelet_sin = torch.sin(freq * x.sum(dim=-1, keepdim=True) + phase_shift)
            
            # Combine and weight
            wavelet_feature = (wavelet_cos + wavelet_sin) * self.wavelet_weights[scale].unsqueeze(0)
            wavelet_features.append(wavelet_feature)
        
        return torch.stack(wavelet_features, dim=-1).sum(dim=-1)
    
    def forward(self, x):
        # Standard linear transformation
        linear_out = self.linear(x)
        
        # Wavelet transformation
        wavelet_out = self.wavelet_transform(x)
        
        # Combine linear and wavelet features
        return torch.relu(linear_out + wavelet_out)

class WIRE(nn.Module):
    """Wavelet Implicit REpresentation network"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 wavelet_scales=4, outermost_linear=True):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(WaveletLayer(in_features, hidden_features, wavelet_scales))
        
        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(WaveletLayer(hidden_features, hidden_features, wavelet_scales))
        
        # Output layer
        if outermost_linear:
            self.layers.append(nn.Linear(hidden_features, out_features))
        else:
            self.layers.append(WaveletLayer(hidden_features, out_features, wavelet_scales))
        
        self.outermost_linear = outermost_linear
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        x = coords
        
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.Linear):
                x = layer(x)
            else:
                x = layer(x)
        
        return x, coords, None  # Return None for omega for consistency

# =============================================================================
# 3. NeRF IMPLEMENTATION
# =============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding using sinusoidal functions"""
    def __init__(self, input_dim, max_freq_log2, num_freqs, 
                 log_sampling=True, include_input=True):
        super().__init__()
        self.input_dim = input_dim
        self.include_input = include_input
        
        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, max_freq_log2, num_freqs)
        else:
            freq_bands = torch.linspace(2.0**0.0, 2.0**max_freq_log2, num_freqs)
        
        self.register_buffer('freq_bands', freq_bands)
        
        # Calculate output dimension
        out_dim = 0
        if include_input:
            out_dim += input_dim
        out_dim += input_dim * len(freq_bands) * 2  # sin and cos for each frequency
        self.out_dim = out_dim
    
    def forward(self, x):
        if self.include_input:
            out = [x]
        else:
            out = []
        
        for freq in self.freq_bands:
            for p_fn in [torch.sin, torch.cos]:
                out.append(p_fn(freq * x))
        
        return torch.cat(out, dim=-1)

class NeRF(nn.Module):
    """Neural Radiance Fields implementation for 2D image fitting"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features,
                 max_freq_log2=10, num_freqs=10, outermost_linear=True):
        super().__init__()
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(
            input_dim=in_features,
            max_freq_log2=max_freq_log2,
            num_freqs=num_freqs,
            log_sampling=True,
            include_input=True
        )
        
        # MLP layers
        self.layers = nn.ModuleList()
        
        # First layer (takes positionally encoded input)
        self.layers.append(nn.Linear(self.pos_encoding.out_dim, hidden_features))
        
        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(nn.Linear(hidden_features, hidden_features))
        
        # Output layer
        self.layers.append(nn.Linear(hidden_features, out_features))
        
        self.init_weights()
    
    def init_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        
        # Apply positional encoding
        x = self.pos_encoding(coords)
        
        # Pass through MLP
        for i, layer in enumerate(self.layers[:-1]):
            x = torch.relu(layer(x))
        
        # Final layer (no activation)
        x = self.layers[-1](x)
        
        return x, coords, None  # Return None for omega for consistency

# =============================================================================
# 4. MLP IMPLEMENTATION
# =============================================================================

class MLP(nn.Module):
    """Standard Multi-Layer Perceptron with ReLU activations"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 outermost_linear=True, dropout_rate=0.0):
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.dropout_rate = dropout_rate
        
        # First layer
        self.layers.append(nn.Linear(in_features, hidden_features))
        if dropout_rate > 0:
            self.layers.append(nn.Dropout(dropout_rate))
        
        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(nn.Linear(hidden_features, hidden_features))
            if dropout_rate > 0:
                self.layers.append(nn.Dropout(dropout_rate))
        
        # Output layer
        self.layers.append(nn.Linear(hidden_features, out_features))
        
        self.outermost_linear = outermost_linear
        self.init_weights()
    
    def init_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                # He initialization for ReLU activations
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(layer.bias)
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        x = coords
        
        # Pass through all layers except the last one with ReLU activation
        for i, layer in enumerate(self.layers[:-1]):
            if isinstance(layer, nn.Linear):
                x = torch.relu(layer(x))
            else:  # Dropout layer
                x = layer(x)
        
        # Final layer (no activation for regression)
        x = self.layers[-1](x)
        
        return x, coords, None  # Return None for omega for consistency

# =============================================================================
# 5. CNN IMPLEMENTATION (NEW)
# =============================================================================

class CoordinateToImageCNN(nn.Module):
    """CNN network that takes coordinates and produces pixel values
    
    This CNN approach works by:
    1. Converting coordinate inputs to a spatial grid
    2. Processing through convolutional layers
    3. Converting back to coordinate-indexed outputs
    """
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 image_size=256, outermost_linear=True):
        super().__init__()
        self.image_size = image_size
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.out_features = out_features
        
        # Initial projection layer to expand coordinates to feature maps
        self.coord_projection = nn.Linear(in_features, hidden_features)
        
        # Build CNN layers
        self.conv_layers = nn.ModuleList()
        
        # First conv layer
        self.conv_layers.append(nn.Conv2d(hidden_features, hidden_features, 
                                         kernel_size=3, padding=1))
        self.conv_layers.append(nn.BatchNorm2d(hidden_features))
        self.conv_layers.append(nn.ReLU(inplace=True))
        
        # Hidden conv layers
        for i in range(hidden_layers):
            self.conv_layers.append(nn.Conv2d(hidden_features, hidden_features, 
                                             kernel_size=3, padding=1))
            self.conv_layers.append(nn.BatchNorm2d(hidden_features))
            self.conv_layers.append(nn.ReLU(inplace=True))
            
            # Add residual connections every 2 layers for deeper networks
            if i > 0 and i % 2 == 0:
                self.conv_layers.append(ResidualBlock(hidden_features))
        
        # Final output layer
        self.output_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1)
        
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        batch_size = coords.shape[0]
        
        # Project coordinates to feature space
        # coords: [H*W, 2] -> [H*W, hidden_features]
        coord_features = self.coord_projection(coords)
        
        # Reshape to spatial grid: [H*W, hidden_features] -> [1, hidden_features, H, W]
        H, W = self.image_size, self.image_size
        x = coord_features.view(H, W, self.hidden_features).permute(2, 0, 1).unsqueeze(0)
        
        # Process through CNN layers
        for layer in self.conv_layers:
            x = layer(x)
        
        # Final output convolution
        x = self.output_conv(x)
        
        # Convert back to coordinate-indexed format: [1, out_features, H, W] -> [H*W, out_features]
        output = x.squeeze(0).permute(1, 2, 0).reshape(-1, self.out_features)
        
        return output, coords, None  # Return None for omega for consistency

class ResidualBlock(nn.Module):
    """Residual block for deeper CNN architectures"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = self.relu(out)
        
        return out

# =============================================================================
# 6. INCODE IMPLEMENTATION (NEW)
# =============================================================================

class INCODEHarmonizer(nn.Module):
    """Harmonizer Network for INCODE - predicts activation function parameters"""
    def __init__(self, latent_dim=64, hidden_layers=3, hidden_features=64):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(nn.Linear(latent_dim, hidden_features))
        self.layers.append(nn.SiLU())
        
        # Hidden layers
        for i in range(hidden_layers - 1):
            self.layers.append(nn.Linear(hidden_features, hidden_features // 2))
            self.layers.append(nn.SiLU())
            hidden_features = hidden_features // 2
        
        # Output layer - predicts a, b, c, d parameters
        self.layers.append(nn.Linear(hidden_features, 4))
        
        self.init_weights()
    
    def init_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.001)
                nn.init.constant_(layer.bias, 0.31)
    
    def forward(self, latent_code):
        x = latent_code
        for layer in self.layers:
            x = layer(x)
        
        # Apply constraints: a >= 1, b >= 1, c >= 0, d >= 0
        # Use exponential for a and b to ensure >= 1, and ReLU for c and d
        a = torch.exp(x[:, 0:1]) + 1  # a >= 1
        b = torch.exp(x[:, 1:2]) + 1  # b >= 1  
        c = torch.relu(x[:, 2:3])     # c >= 0
        d = torch.relu(x[:, 3:4])     # d >= 0
        
        return torch.cat([a, b, c, d], dim=1)

class INCODEComposer(nn.Module):
    """Composer Network for INCODE with adaptive sinusoidal activation"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 w0=30.0, outermost_linear=True):
        super().__init__()
        
        self.w0 = w0
        self.outermost_linear = outermost_linear
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(nn.Linear(in_features, hidden_features))
        
        # Hidden layers
        for i in range(hidden_layers):
            self.layers.append(nn.Linear(hidden_features, hidden_features))
        
        # Output layer
        if outermost_linear:
            self.layers.append(nn.Linear(hidden_features, out_features))
        else:
            self.layers.append(nn.Linear(hidden_features, out_features))
        
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            # First layer initialization (similar to SIREN)
            self.layers[0].weight.uniform_(-1 / self.layers[0].in_features, 
                                         1 / self.layers[0].in_features)
            
            # Hidden layers initialization
            for i in range(1, len(self.layers)):
                if i < len(self.layers) - 1 or not self.outermost_linear:
                    bound = np.sqrt(6 / self.layers[i].in_features) / self.w0
                    self.layers[i].weight.uniform_(-bound, bound)
                else:
                    # Final linear layer
                    bound = np.sqrt(6 / self.layers[i].in_features) / self.w0
                    self.layers[i].weight.uniform_(-bound, bound)
    
    def forward(self, coords, activation_params):
        # activation_params: [batch_size, 4] -> [a, b, c, d]
        a, b, c, d = activation_params[:, 0:1], activation_params[:, 1:2], \
                     activation_params[:, 2:3], activation_params[:, 3:4]
        
        x = coords
        
        # Process through layers with adaptive activation
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            # Apply adaptive sinusoidal activation (except for final layer if outermost_linear)
            if i < len(self.layers) - 1 or not self.outermost_linear:
                # INCODE activation: a * sin(b * w0 * x + c) + d
                x = a * torch.sin(b * self.w0 * x + c) + d
        
        return x

class TaskSpecificEncoder(nn.Module):
    """Simple task-specific encoder for generating latent codes"""
    def __init__(self, image_size=256, latent_dim=64):
        super().__init__()
        self.image_size = image_size
        self.latent_dim = latent_dim
        
        # Simple CNN encoder (mimicking ResNet-like behavior)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, latent_dim)
        )
        
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)
    
    def forward(self, ground_truth):
        # Convert ground truth to image format for encoding
        # ground_truth: [H*W, 1] -> [1, 1, H, W]
        H, W = self.image_size, self.image_size
        image = ground_truth.view(H, W).unsqueeze(0).unsqueeze(0)
        
        # Extract features
        latent = self.conv_layers(image)
        return latent

class INCODE(nn.Module):
    """INCODE: Implicit Neural Conditioning with Prior Knowledge Embeddings"""
    def __init__(self, in_features, hidden_features, hidden_layers, out_features,
                 w0=30.0, latent_dim=64, harmonizer_layers=3, harmonizer_features=64,
                 outermost_linear=True, image_size=256):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # Task-specific encoder (pre-trained model)
        self.task_encoder = TaskSpecificEncoder(image_size=image_size, latent_dim=latent_dim)
        
        # Harmonizer network
        self.harmonizer = INCODEHarmonizer(
            latent_dim=latent_dim,
            hidden_layers=harmonizer_layers,
            hidden_features=harmonizer_features
        )
        
        # Composer network
        self.composer = INCODEComposer(
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=out_features,
            w0=w0,
            outermost_linear=outermost_linear
        )
        
        # Store ground truth for latent code generation
        self.ground_truth = None
        
    def set_ground_truth(self, ground_truth):
        """Set ground truth for latent code generation"""
        self.ground_truth = ground_truth
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True)
        
        # Generate latent code from ground truth (simulating pre-trained model)
        if self.ground_truth is not None:
            with torch.no_grad():
                latent_code = self.task_encoder(self.ground_truth)
        else:
            # Fallback: use random latent code
            latent_code = torch.randn(1, self.latent_dim, device=coords.device)
        
        # Predict activation parameters using harmonizer
        activation_params = self.harmonizer(latent_code)
        
        # Expand activation parameters to match coordinate batch size
        if activation_params.shape[0] == 1 and coords.shape[0] > 1:
            activation_params = activation_params.expand(coords.shape[0], -1)
        
        # Generate output using composer with adaptive activation
        output = self.composer(coords, activation_params)
        
        return output, coords, activation_params

# =============================================================================
# TRAINING AND EVALUATION FUNCTIONS (Updated to handle 6 methods)
# =============================================================================

def calculate_metrics(pred_img, gt_img):
    """Calculate various image quality metrics"""
    pred_np = pred_img.cpu().detach().numpy()
    gt_np = gt_img.cpu().detach().numpy()
    
    # Normalize to [0, 1] range
    pred_np = (pred_np + 1) / 2
    gt_np = (gt_np + 1) / 2
    
    pred_np = np.clip(pred_np, 0, 1)
    gt_np = np.clip(gt_np, 0, 1)
    
    # Calculate metrics
    mse = np.mean((pred_np - gt_np) ** 2)
    psnr_val = psnr(gt_np, pred_np, data_range=1.0)
    ssim_val = ssim(gt_np, pred_np, data_range=1.0, channel_axis=None)
    mae = np.mean(np.abs(pred_np - gt_np))
    
    return {
        'MSE': mse,
        'PSNR': psnr_val,
        'SSIM': ssim_val,
        'MAE': mae
    }

def train_model(model, model_name, model_input, ground_truth, total_steps=500, 
                steps_til_summary=50, lr=1e-4, device='cuda'):
    """Training function for all models"""
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    optimizer = torch.optim.Adam(lr=lr, params=model.parameters())
    
    # Training metrics
    training_start_time = time.time()
    losses = []
    best_loss = float('inf')
    best_model_state = None
    
    # Calculate model complexity
    param_count = count_parameters(model)
    flops = calculate_flops(model, model_input, model_name)
    flops_formatted = format_flops(flops)
    
    print(f"Model parameters: {param_count:,}")
    print(f"Model FLOPs: {flops_formatted} ({flops:,} ops)")
    
    for step in range(total_steps):
        model_output, coords, omega_values = model(model_input)
        loss = ((model_output - ground_truth)**2).mean()
        current_loss = loss.item()
        losses.append(current_loss)
        
        # Save best model
        if current_loss < best_loss:
            best_loss = current_loss
            best_model_state = model.state_dict().copy()
        
        if not step % steps_til_summary:
            print(f"Step {step:4d}, Loss {current_loss:.6e}, Best {best_loss:.6e}")
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    training_time = time.time() - training_start_time
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    with torch.no_grad():
        final_output, _, final_omega = model(model_input)
        final_loss = ((final_output - ground_truth)**2).mean().item()
        
        # Calculate metrics
        pred_img = final_output.view(256, 256)
        gt_img = ground_truth.view(256, 256)
        metrics = calculate_metrics(pred_img, gt_img)
    
    results = {
        'model_name': model_name,
        'final_loss': final_loss,
        'best_loss': best_loss,
        'training_time': training_time,
        'total_steps': total_steps,
        'metrics': metrics,
        'losses': losses,
        'final_output': final_output,
        'final_omega': final_omega,
        'param_count': param_count,
        'flops': flops,
        'flops_formatted': flops_formatted
    }
    
    print(f"\n{model_name} Results:")
    print(f"  Training time: {training_time:.2f} seconds")
    print(f"  Final loss: {final_loss:.6e}")
    print(f"  Best loss: {best_loss:.6e}")
    print(f"  Parameters: {param_count:,}")
    print(f"  FLOPs: {flops_formatted}")
    print(f"  PSNR: {metrics['PSNR']:.2f} dB")
    print(f"  SSIM: {metrics['SSIM']:.4f}")
    
    return results

def plot_comparison_results(results_list, ground_truth):
    """Plot comprehensive comparison results for all 6 methods"""
    print(f"\n📊 Generating Comparison Visualization...")
    
    num_models = len(results_list)
    fig, axes = plt.subplots(3, num_models + 1, figsize=(4 * (num_models + 1), 12))
    
    if num_models == 1:
        axes = axes.reshape(3, -1)
    
    # Ground truth (first column)
    gt_img = ground_truth.view(256, 256).cpu().numpy()
    axes[0, 0].imshow(gt_img, cmap='gray')
    axes[0, 0].set_title('Ground Truth', fontsize=10, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Empty plots for ground truth column
    axes[1, 0].axis('off')
    axes[2, 0].axis('off')
    
    # Model results
    for i, results in enumerate(results_list):
        col = i + 1
        model_name = results['model_name']
        
        # Reconstruction
        pred_img = results['final_output'].cpu().view(256, 256).detach().numpy()
        axes[0, col].imshow(pred_img, cmap='gray')
        axes[0, col].set_title(f'{model_name}\nPSNR: {results["metrics"]["PSNR"]:.2f}dB', 
                              fontsize=9, fontweight='bold')
        axes[0, col].axis('off')
        
        # Error map
        error_img = np.abs(gt_img - pred_img)
        im_error = axes[1, col].imshow(error_img, cmap='hot')
        axes[1, col].set_title(f'Error Map\nMSE: {results["metrics"]["MSE"]:.6f}', fontsize=8)
        axes[1, col].axis('off')
        plt.colorbar(im_error, ax=axes[1, col], shrink=0.6)
        
        # Training loss
        axes[2, col].plot(results['losses'], linewidth=2)
        axes[2, col].set_xlabel('Training Steps', fontsize=8)
        axes[2, col].set_ylabel('MSE Loss', fontsize=8)
        axes[2, col].set_title(f'Training Loss\nFinal: {results["best_loss"]:.6e}', fontsize=8)
        axes[2, col].set_yscale('log')
        axes[2, col].grid(True, alpha=0.3)
        axes[2, col].tick_params(labelsize=7)
    
    plt.suptitle('6-Method Comparison: WIRE vs NeRF vs CNN-Adaptive SIREN vs MLP vs CNN vs INCODE', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("six_method_comparison_results.jpg", dpi=300, bbox_inches='tight')
    plt.show()

def create_metrics_comparison_table(results_list):
    """Create a comprehensive comparison table for all methods"""
    print(f"\n📋 Generating Metrics Comparison Table...")
    
    # Create comparison data
    comparison_data = []
    for results in results_list:
        row = {
            'Method': results['model_name'],
            'PSNR (dB)': f"{results['metrics']['PSNR']:.2f}",
            'SSIM': f"{results['metrics']['SSIM']:.4f}",
            'MSE': f"{results['metrics']['MSE']:.6f}",
            'MAE': f"{results['metrics']['MAE']:.6f}",
            'Parameters': f"{results['param_count']:,}",
            'FLOPs': results['flops_formatted'],
            'Training Time (s)': f"{results['training_time']:.2f}",
            'Final Loss': f"{results['best_loss']:.6e}"
        }
        comparison_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(comparison_data)
    
    # Display table
    print("\n" + "="*120)
    print("COMPREHENSIVE COMPARISON RESULTS - 5 METHODS (Including FLOPs)")
    print("="*120)
    print(df.to_string(index=False))
    print("="*120)
    
    # Save to CSV
    df.to_csv("six_method_comparison_metrics.csv", index=False)
    print(f"Comparison metrics saved to: six_method_comparison_metrics.csv")
    
    # Save training errors/losses properly
    save_training_errors(results_list)
    
    return df

def save_training_errors(results_list):
    """Save training errors/losses for all methods in a proper format"""
    print(f"\n💾 Saving Training Errors...")
    
    # Method 1: Save all losses in a single CSV with columns for each method
    max_steps = max(len(results['losses']) for results in results_list)
    
    # Create a DataFrame where each column represents a method's training losses
    training_data = {'Step': list(range(max_steps))}
    
    for results in results_list:
        method_name = results['model_name']
        losses = results['losses']
        
        # Pad shorter loss sequences with NaN or repeat last value
        if len(losses) < max_steps:
            # Option 1: Pad with NaN
            padded_losses = losses + [np.nan] * (max_steps - len(losses))
            # Option 2: Repeat last value (uncomment if preferred)
            # padded_losses = losses + [losses[-1]] * (max_steps - len(losses))
        else:
            padded_losses = losses
        
        training_data[f'{method_name}_Loss'] = padded_losses
    
    # Create DataFrame and save
    training_df = pd.DataFrame(training_data)
    training_df.to_csv("six_method_training_losses.csv", index=False)
    print(f"Training losses saved to: six_method_training_losses.csv")
    
    # Method 2: Save individual method files (optional)
    for results in results_list:
        method_name = results['model_name'].replace(' ', '_').replace('-', '_')
        method_data = {
            'Step': list(range(len(results['losses']))),
            'Loss': results['losses'],
            'Method': [results['model_name']] * len(results['losses'])
        }
        method_df = pd.DataFrame(method_data)
        method_df.to_csv(f"training_losses_{method_name.lower()}.csv", index=False)
    
    print(f"Individual method training losses saved as separate CSV files")
    
    # Method 3: Save training summary statistics
    training_summary = []
    for results in results_list:
        losses = results['losses']
        summary_row = {
            'Method': results['model_name'],
            'Initial_Loss': losses[0] if losses else 0,
            'Final_Loss': losses[-1] if losses else 0,
            'Best_Loss': min(losses) if losses else 0,
            'Worst_Loss': max(losses) if losses else 0,
            'Mean_Loss': np.mean(losses) if losses else 0,
            'Std_Loss': np.std(losses) if losses else 0,
            'Loss_Reduction': (losses[0] - losses[-1]) if losses and len(losses) > 1 else 0,
            'Loss_Reduction_Percent': ((losses[0] - losses[-1]) / losses[0] * 100) if losses and len(losses) > 1 and losses[0] != 0 else 0,
            'Total_Steps': len(losses),
            'Convergence_Step': next((i for i, loss in enumerate(losses) if loss <= min(losses) * 1.01), len(losses))
        }
        training_summary.append(summary_row)
    
    summary_df = pd.DataFrame(training_summary)
    summary_df.to_csv("six_method_training_summary.csv", index=False)
    print(f"Training summary statistics saved to: six_method_training_summary.csv")
    
    return training_df, summary_df
    
    # Save to CSV
    df.to_csv("six_method_comparison_metrics.csv", index=False)
    print(f"Comparison metrics saved to: six_method_comparison_metrics.csv")
    
    return df

def plot_metrics_bar_chart(results_list):
    """Create bar charts for key metrics comparison across all 6 methods"""
    methods = [results['model_name'] for results in results_list]
    psnr_values = [results['metrics']['PSNR'] for results in results_list]
    ssim_values = [results['metrics']['SSIM'] for results in results_list]
    param_counts = [results['param_count'] for results in results_list]
    training_times = [results['training_time'] for results in results_list]
    flops_values = [results['flops'] for results in results_list]
    
    # Color scheme for 6 methods
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'mediumpurple', 'lightpink']
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # PSNR comparison
    bars1 = axes[0, 0].bar(methods, psnr_values, alpha=0.8, color=colors)
    axes[0, 0].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0, 0].set_title('Peak Signal-to-Noise Ratio', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    axes[0, 0].tick_params(axis='x', rotation=45, labelsize=10)
    for i, (bar, val) in enumerate(zip(bars1, psnr_values)):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                       f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # SSIM comparison
    bars2 = axes[0, 1].bar(methods, ssim_values, alpha=0.8, color=colors)
    axes[0, 1].set_ylabel('SSIM', fontsize=12)
    axes[0, 1].set_title('Structural Similarity Index', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    axes[0, 1].tick_params(axis='x', rotation=45, labelsize=10)
    for i, (bar, val) in enumerate(zip(bars2, ssim_values)):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                       f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Parameter count comparison
    bars3 = axes[0, 2].bar(methods, param_counts, alpha=0.8, color=colors)
    axes[0, 2].set_ylabel('Number of Parameters', fontsize=12)
    axes[0, 2].set_title('Model Complexity', fontsize=14, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    axes[0, 2].tick_params(axis='x', rotation=45, labelsize=10)
    for i, (bar, val) in enumerate(zip(bars3, param_counts)):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(param_counts)*0.01, 
                       f'{val:,}', ha='center', va='bottom', fontweight='bold', rotation=45, fontsize=9)
    
    # Training time comparison
    bars4 = axes[1, 0].bar(methods, training_times, alpha=0.8, color=colors)
    axes[1, 0].set_ylabel('Training Time (seconds)', fontsize=12)
    axes[1, 0].set_title('Training Efficiency', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    axes[1, 0].tick_params(axis='x', rotation=45, labelsize=10)
    for i, (bar, val) in enumerate(zip(bars4, training_times)):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(training_times)*0.01, 
                       f'{val:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # FLOPs comparison
    bars5 = axes[1, 1].bar(methods, flops_values, alpha=0.8, color=colors)
    axes[1, 1].set_ylabel('FLOPs', fontsize=12)
    axes[1, 1].set_title('Computational Complexity', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    axes[1, 1].tick_params(axis='x', rotation=45, labelsize=10)
    axes[1, 1].set_yscale('log')  # Log scale for better visualization
    for i, (bar, val, formatted) in enumerate(zip(bars5, flops_values, [r['flops_formatted'] for r in results_list])):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
                       formatted, ha='center', va='bottom', fontweight='bold', rotation=45, fontsize=9)
    
    # Efficiency ratio: PSNR per GFLOP
    efficiency_ratios = [psnr / (flops / 1e9) for psnr, flops in zip(psnr_values, flops_values)]
    bars6 = axes[1, 2].bar(methods, efficiency_ratios, alpha=0.8, color=colors)
    axes[1, 2].set_ylabel('PSNR per GFLOP', fontsize=12)
    axes[1, 2].set_title('Computational Efficiency', fontsize=14, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    axes[1, 2].tick_params(axis='x', rotation=45, labelsize=10)
    for i, (bar, val) in enumerate(zip(bars6, efficiency_ratios)):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(efficiency_ratios)*0.01, 
                       f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.suptitle('Quantitative Metrics Comparison - 6 Methods (Including FLOPs)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("six_method_metrics_comparison.jpg", dpi=300, bbox_inches='tight')
    plt.show()

def save_comprehensive_summary(results_list, save_path="six_method_comparison_summary.txt"):
    """Save comprehensive comparison summary for all 6 methods"""
    with open(save_path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("COMPREHENSIVE COMPARISON: WIRE vs NeRF vs CNN-ADAPTIVE SIREN vs MLP vs CNN vs INCODE\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("EXPERIMENTAL SETUP:\n")
        f.write("-" * 20 + "\n")
        f.write("• Task: 2D Image Fitting (Cameraman image, 256x256)\n")
        f.write("• All models use identical network architecture where applicable\n")
        f.write("• Hidden features: 256, Hidden layers: 3, Outermost linear: True\n")
        f.write("• Training: Variable steps, Learning rate: 1e-4, Adam optimizer\n")
        f.write("• Evaluation metrics: PSNR, SSIM, MSE, MAE, FLOPs\n")
        f.write("• Methods compared: 6 different approaches\n")
        f.write("\n")
        
        # Best performer analysis
        best_psnr = max(results_list, key=lambda x: x['metrics']['PSNR'])
        best_ssim = max(results_list, key=lambda x: x['metrics']['SSIM'])
        best_time = min(results_list, key=lambda x: x['training_time'])
        best_params = min(results_list, key=lambda x: x['param_count'])
        best_flops = min(results_list, key=lambda x: x['flops'])
        
        f.write("BEST PERFORMERS:\n")
        f.write("-" * 20 + "\n")
        f.write(f"• Highest PSNR: {best_psnr['model_name']} ({best_psnr['metrics']['PSNR']:.2f} dB)\n")
        f.write(f"• Highest SSIM: {best_ssim['model_name']} ({best_ssim['metrics']['SSIM']:.4f})\n")
        f.write(f"• Fastest Training: {best_time['model_name']} ({best_time['training_time']:.2f}s)\n")
        f.write(f"• Fewest Parameters: {best_params['model_name']} ({best_params['param_count']:,})\n")
        f.write(f"• Lowest FLOPs: {best_flops['model_name']} ({best_flops['flops_formatted']})\n")
        f.write("\n")
        
        f.write("DETAILED RESULTS:\n")
        f.write("-" * 20 + "\n")
        for i, results in enumerate(results_list, 1):
            f.write(f"{i}. {results['model_name'].upper()}:\n")
            f.write(f"   • PSNR: {results['metrics']['PSNR']:.2f} dB\n")
            f.write(f"   • SSIM: {results['metrics']['SSIM']:.4f}\n")
            f.write(f"   • MSE: {results['metrics']['MSE']:.6f}\n")
            f.write(f"   • MAE: {results['metrics']['MAE']:.6f}\n")
            f.write(f"   • Parameters: {results['param_count']:,}\n")
            f.write(f"   • FLOPs: {results['flops_formatted']} ({results['flops']:,} ops)\n")
            f.write(f"   • Training Time: {results['training_time']:.2f}s\n")
            f.write(f"   • Final Loss: {results['best_loss']:.6e}\n")
            f.write(f"   • Efficiency (PSNR/GFLOP): {results['metrics']['PSNR'] / (results['flops'] / 1e9):.2f}\n")
            f.write("\n")
        
        f.write("METHOD CHARACTERISTICS:\n")
        f.write("-" * 25 + "\n")
        f.write("1. CNN-ADAPTIVE SIREN:\n")
        f.write("   • Spatially-varying omega_0 via CNN\n")
        f.write("   • Leverages spatial locality and translation invariance\n")
        f.write("   • Adaptive frequency representation\n")
        f.write("   • Good for spatially varying signal complexity\n")
        f.write("\n")
        f.write("2. WIRE (Wavelet Implicit REpresentation):\n")
        f.write("   • Multi-scale wavelet decomposition\n")
        f.write("   • Captures both fine details and global structure\n")
        f.write("   • Hierarchical frequency representation\n")
        f.write("   • Efficient multi-resolution learning\n")
        f.write("\n")
        f.write("3. NeRF (Neural Radiance Fields):\n")
        f.write("   • Positional encoding with sinusoidal functions\n")
        f.write("   • High-frequency detail capture\n")
        f.write("   • Standard MLP with ReLU activations\n")
        f.write("   • Well-established baseline method\n")
        f.write("\n")
        f.write("4. MLP (Multi-Layer Perceptron):\n")
        f.write("   • Standard feedforward neural network\n")
        f.write("   • ReLU activations with optional dropout\n")
        f.write("   • Simple baseline architecture\n")
        f.write("   • He initialization for stable training\n")
        f.write("\n")
        f.write("5. CNN (Convolutional Neural Network):\n")
        f.write("   • Spatial convolutions with coordinate projection\n")
        f.write("   • Batch normalization and residual connections\n")
        f.write("   • Translation equivariance and local feature learning\n")
        f.write("   • Grid-based processing with spatial inductive biases\n")
        f.write("\n")
        f.write("6. INCODE (Implicit Neural Conditioning):\n")
        f.write("   • Adaptive sinusoidal activation with prior knowledge\n")
        f.write("   • Harmonizer network predicts activation parameters\n")
        f.write("   • Task-specific encoder for latent conditioning\n")
        f.write("   • Dynamic control of frequency and amplitude\n")
        f.write("\n")
        
        f.write("KEY FINDINGS:\n")
        f.write("-" * 15 + "\n")
        # Determine winner
        if best_psnr['model_name'] == best_ssim['model_name']:
            winner = best_psnr['model_name']
            f.write(f"• {winner} achieves the best overall image quality\n")
        else:
            f.write(f"• Image quality results are mixed across methods\n")
        
        f.write(f"• Parameter efficiency varies significantly across methods\n")
        f.write(f"• Training times reflect architectural complexity\n")
        f.write(f"• FLOPs provide insight into computational requirements\n")
        f.write(f"• Each method has distinct advantages for different aspects\n")
        f.write(f"• INCODE introduces novel conditioning mechanism\n")
        f.write(f"• Trade-offs between accuracy, efficiency, and complexity\n")
        f.write("\n")
        
        f.write("RECOMMENDATIONS:\n")
        f.write("-" * 18 + "\n")
        f.write("• For highest quality: Use the method with best PSNR/SSIM\n")
        f.write("• For efficiency: Consider parameter count vs. performance trade-off\n")
        f.write("• For spatial adaptation: CNN-Adaptive SIREN shows promise\n")
        f.write("• For multi-scale features: WIRE provides hierarchical representation\n")
        f.write("• For established baseline: NeRF offers reliable performance\n")
        f.write("• For simplicity: MLP provides straightforward implementation\n")
        f.write("• For spatial biases: CNN leverages convolution and translation equivariance\n")
        f.write("• For adaptive control: INCODE offers dynamic activation conditioning\n")
        f.write("\n")
        
        f.write("=" * 100 + "\n")
        f.write("Report generated on: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 100 + "\n")
    
    print(f"Comprehensive summary saved to: {save_path}")

# =============================================================================
# MAIN EXECUTION - ENHANCED FOR 6 METHODS
# =============================================================================

if __name__ == "__main__":
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load dataset
    cameraman = ImageFitting(256)
    dataloader = DataLoader(cameraman, batch_size=1, pin_memory=True, num_workers=0)
    
    model_input, ground_truth = next(iter(dataloader))
    if device == 'cuda':
        model_input, ground_truth = model_input.cuda(), ground_truth.cuda()
    
    # Training parameters (identical for all models)
    total_steps = 500
    steps_til_summary = 50
    lr = 1e-4
    
    # Network architecture parameters (identical for all models where applicable)
    in_features = 2
    hidden_features = 256
    hidden_layers = 3
    out_features = 1
    outermost_linear = True
    
    print(f"\n{'='*100}")
    print("COMPREHENSIVE COMPARISON: WIRE vs NeRF vs CNN-ADAPTIVE SIREN vs MLP vs CNN vs INCODE")
    print(f"{'='*100}")
    print(f"Network Architecture (identical where applicable):")
    print(f"  • Input features: {in_features}")
    print(f"  • Hidden features: {hidden_features}")
    print(f"  • Hidden layers: {hidden_layers}")
    print(f"  • Output features: {out_features}")
    print(f"  • Outermost linear: {outermost_linear}")
    print(f"Training Parameters:")
    print(f"  • Total steps: {total_steps}")
    print(f"  • Learning rate: {lr}")
    print(f"  • Optimizer: Adam")
    print(f"  • Device: {device}")
    
    # Store all results
    all_results = []
    
    # 1. Train CNN-based Adaptive SIREN
    print(f"\n🔬 Training CNN-based Adaptive SIREN...")
    omega_params = {
        'hidden_features': 128,
        'hidden_layers': 3,
        'min_omega': 1.0,
        'max_omega': 200.0,
        'image_size': 256
    }
    
    cnn_siren = AdaptiveSiren(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        outermost_linear=outermost_linear,
        omega_network_params=omega_params
    )
    
    if device == 'cuda':
        cnn_siren.cuda()
    
    cnn_results = train_model(
        cnn_siren, "CNN-Adaptive SIREN", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(cnn_results)
    
    # 2. Train WIRE
    print(f"\n🌊 Training WIRE...")
    wire_model = WIRE(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        wavelet_scales=4,
        outermost_linear=outermost_linear
    )
    
    if device == 'cuda':
        wire_model.cuda()
    
    wire_results = train_model(
        wire_model, "WIRE", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(wire_results)
    
    # 3. Train NeRF
    print(f"\n🎯 Training NeRF...")
    nerf_model = NeRF(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        max_freq_log2=10,
        num_freqs=10,
        outermost_linear=outermost_linear
    )
    
    if device == 'cuda':
        nerf_model.cuda()
    
    nerf_results = train_model(
        nerf_model, "NeRF", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(nerf_results)
    
    # 4. Train MLP
    print(f"\n🧠 Training MLP...")
    mlp_model = MLP(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        outermost_linear=outermost_linear,
        dropout_rate=0.0  # No dropout for fair comparison
    )
    
    if device == 'cuda':
        mlp_model.cuda()
    
    mlp_results = train_model(
        mlp_model, "MLP", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(mlp_results)
    
    # 5. Train CNN
    print(f"\n🏗️ Training CNN...")
    cnn_model = CoordinateToImageCNN(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        image_size=256,
        outermost_linear=outermost_linear
    )
    
    if device == 'cuda':
        cnn_model.cuda()
    
    cnn_results = train_model(
        cnn_model, "CNN", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(cnn_results)
    
    # 6. Train INCODE
    print(f"\n🎨 Training INCODE...")
    incode_model = INCODE(
        in_features=in_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        out_features=out_features,
        w0=30.0,
        latent_dim=64,
        harmonizer_layers=3,
        harmonizer_features=64,
        outermost_linear=outermost_linear,
        image_size=256
    )
    
    if device == 'cuda':
        incode_model.cuda()
    
    # Set ground truth for INCODE's task-specific encoder
    incode_model.set_ground_truth(ground_truth)
    
    incode_results = train_model(
        incode_model, "INCODE", model_input, ground_truth,
        total_steps, steps_til_summary, lr, device
    )
    all_results.append(incode_results)
    
    # Generate comprehensive comparison
    print(f"\n{'='*100}")
    print("GENERATING COMPREHENSIVE COMPARISON ANALYSIS - 6 METHODS")
    print(f"{'='*100}")
    
    # 1. Create comparison table
    comparison_df = create_metrics_comparison_table(all_results)
    
    # 2. Plot comparison results
    plot_comparison_results(all_results, ground_truth)
    
    # 3. Plot metrics bar charts
    plot_metrics_bar_chart(all_results)
    
    # 4. Save comprehensive summary
    save_comprehensive_summary(all_results, "six_method_comprehensive_summary.txt")

    # 6. Save training errors
    save_training_errors(all_results)
    
    # 5. Save detailed results to CSV
    detailed_results = []
    for results in all_results:
        detailed_row = {
            'Method': results['model_name'],
            'PSNR': results['metrics']['PSNR'],
            'SSIM': results['metrics']['SSIM'],
            'MSE': results['metrics']['MSE'],
            'MAE': results['metrics']['MAE'],
            'Parameters': results['param_count'],
            'FLOPs': results['flops'],
            'FLOPs_Formatted': results['flops_formatted'],
            'Training_Time': results['training_time'],
            'Final_Loss': results['best_loss'],
            'Total_Steps': results['total_steps'],
            'Efficiency_PSNR_per_GFLOP': results['metrics']['PSNR'] / (results['flops'] / 1e9)
        }
        detailed_results.append(detailed_row)
    
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_csv("six_method_detailed_results.csv", index=False)
    
    # Final summary
    print(f"\n{'='*100}")
    print("6-METHOD COMPARISON COMPLETE - SUMMARY")
    print(f"{'='*100}")
    
    # Find best performers
    best_psnr = max(all_results, key=lambda x: x['metrics']['PSNR'])
    best_ssim = max(all_results, key=lambda x: x['metrics']['SSIM'])
    fastest = min(all_results, key=lambda x: x['training_time'])
    most_efficient = min(all_results, key=lambda x: x['param_count'])
    lowest_flops = min(all_results, key=lambda x: x['flops'])
    
    print(f"\n🏆 WINNERS:")
    print(f"  • Best PSNR: {best_psnr['model_name']} ({best_psnr['metrics']['PSNR']:.2f} dB)")
    print(f"  • Best SSIM: {best_ssim['model_name']} ({best_ssim['metrics']['SSIM']:.4f})")
    print(f"  • Fastest Training: {fastest['model_name']} ({fastest['training_time']:.2f}s)")
    print(f"  • Most Parameter Efficient: {most_efficient['model_name']} ({most_efficient['param_count']:,} params)")
    print(f"  • Lowest FLOPs: {lowest_flops['model_name']} ({lowest_flops['flops_formatted']})")
    
    print(f"\n📁 GENERATED FILES:")
    print(f"  • six_method_comparison_results.jpg - Visual comparison")
    print(f"  • six_method_metrics_comparison.jpg - Quantitative metrics")
    print(f"  • six_method_comparison_metrics.csv - Summary metrics table")
    print(f"  • six_method_detailed_results.csv - Detailed results")
    print(f"  • six_method_comprehensive_summary.txt - Full analysis")
    
    print(f"\n🔍 KEY INSIGHTS:")
    all_psnr = [r['metrics']['PSNR'] for r in all_results]
    all_ssim = [r['metrics']['SSIM'] for r in all_results]
    all_params = [r['param_count'] for r in all_results]
    all_times = [r['training_time'] for r in all_results]
    all_flops = [r['flops'] for r in all_results]
    
    print(f"  • PSNR range: {min(all_psnr):.2f} - {max(all_psnr):.2f} dB")
    print(f"  • SSIM range: {min(all_ssim):.4f} - {max(all_ssim):.4f}")
    print(f"  • Parameter range: {min(all_params):,} - {max(all_params):,}")
    print(f"  • Training time range: {min(all_times):.2f}s - {max(all_times):.2f}s")
    print(f"  • FLOPs range: {format_flops(min(all_flops))} - {format_flops(max(all_flops))}")
    
    # Method-specific insights
    print(f"\n🎓 METHOD-SPECIFIC INSIGHTS:")
    for result in all_results:
        name = result['model_name']
        psnr = result['metrics']['PSNR']
        params = result['param_count']
        flops = result['flops_formatted']
        
        if 'CNN-Adaptive' in name:
            print(f"  • {name}: Spatial adaptation, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
        elif 'WIRE' in name:
            print(f"  • {name}: Multi-scale wavelets, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
        elif 'NeRF' in name:
            print(f"  • {name}: Positional encoding, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
        elif 'MLP' == name:
            print(f"  • {name}: Standard feedforward, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
        elif 'CNN' == name:
            print(f"  • {name}: Spatial convolutions, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
        elif 'INCODE' == name:
            print(f"  • {name}: Adaptive conditioning, PSNR={psnr:.2f}dB, {params:,} params, {flops}")
    
    # Performance ranking
    print(f"\n📊 PERFORMANCE RANKING (by PSNR):")
    sorted_results = sorted(all_results, key=lambda x: x['metrics']['PSNR'], reverse=True)
    for i, result in enumerate(sorted_results, 1):
        print(f"  {i}. {result['model_name']}: {result['metrics']['PSNR']:.2f} dB")
    
    print(f"\n💡 ARCHITECTURAL INSIGHTS:")
    print(f"  • Implicit methods vs. explicit spatial processing show diverse approaches")
    print(f"  • INCODE introduces novel conditioning with prior knowledge")
    print(f"  • FLOPs reveal computational complexity differences")
    print(f"  • Parameter efficiency varies significantly across architectures")
    print(f"  • Each method excels in different aspects of the task")
    
    print(f"\n🎯 INCODE-SPECIFIC OBSERVATIONS:")
    incode_result = next(r for r in all_results if r['model_name'] == 'INCODE')
    print(f"  • INCODE uses adaptive sinusoidal activation function")
    print(f"  • Harmonizer network predicts a, b, c, d parameters dynamically")
    print(f"  • Task-specific encoder provides conditioning information")
    print(f"  • Performance: PSNR={incode_result['metrics']['PSNR']:.2f}dB, {incode_result['param_count']:,} params")
    print(f"  • Computational cost: {incode_result['flops_formatted']}")
    
    print(f"\n{'='*100}")
    print("All 6-method comparisons completed successfully!")
    print(f"{'='*100}")
    
    

