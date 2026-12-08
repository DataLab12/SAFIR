#!/usr/bin/env python
# coding: utf-8

# In[16]:


# import tinycudann as tcnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from PIL import Image
import numpy as np
import time
import einops
import matplotlib.pyplot as plt

# %matplotlib inline

def make_grid(shape, flatten=True, center=False):
    """
    Make grid coordinates in the range [-1, 1].
    If center is True, the coordinates are at grid centers.
    Else, the coordinates reach the [-1, 1] boundary.
    """
    coord_seqs = []
    for i, n in enumerate(shape):
        if center:
            c = 1 / n
            seq = -1 + c + 2 * c * torch.arange(n).float()
        else:
            c = 1 / (n - 1)
            seq = -1 + 2 * c * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing="ij"), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret

# Create a dummy image for testing if no image file exists
try:
    image_path = "img_001_SRF_2_HR.png"
    img = Image.open(image_path)
except FileNotFoundError:
    # Create a simple test pattern if image doesn't exist
    print("Creating dummy test image...")
    sidelength = 512
    x = np.linspace(-1, 1, sidelength)
    y = np.linspace(-1, 1, sidelength)
    X, Y = np.meshgrid(x, y)
    
    # Create a simple pattern with multiple frequencies
    pattern = np.sin(5 * X) * np.cos(3 * Y) + 0.5 * np.sin(10 * X * Y)
    pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
    
    # Convert to RGB
    dummy_img = np.stack([pattern, pattern * 0.8, pattern * 0.6], axis=2)
    dummy_img = (dummy_img * 255).astype(np.uint8)
    img = Image.fromarray(dummy_img)

sidelength = 512
image_transform = transforms.Compose([
    transforms.CenterCrop(min(img.size)),
    transforms.Resize((sidelength, sidelength)),
    transforms.ToTensor(),
    transforms.Normalize(mean=0.5, std=0.5),
])

img = image_transform(img)  # c x h x w
gt = einops.rearrange(img, "c h w -> (h w) c")
gt_img = einops.rearrange(img, "c h w -> h w c").cpu().detach().numpy() * 0.5 + 0.5

n_input_dims = 2
n_output_dims = img.shape[0]  # Number of channels (RGB = 3, grayscale = 1)

def img_fft(img):
    # img: np.array, shape (sidelength, sidelength)
    return np.log(np.abs(np.fft.fftshift(np.fft.fft2(img))) + 1e-10)

def rgb2gray(rgb):
    # rgb: np.array, shape (sidelength, sidelength, 3) value range [0, 1]
    return np.dot(rgb[..., :3], [0.299, 0.587, 0.114])

# Display the image
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(gt_img)
axes[0].set_title("Original Image")

if gt_img.shape[-1] == 3:
    fft_img = img_fft(rgb2gray(gt_img))
else:
    fft_img = img_fft(gt_img[:, :, 0])
    
im = axes[1].imshow(fft_img, vmin=2, vmax=8, interpolation="none")
axes[1].set_title("FFT of Image")
plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.show()

# CPU-compatible version setup
random_seed = 42
torch.manual_seed(random_seed)

# --- Simple Fourier Feature Encoder (replaces HashGrid) ---
class FourierFeatureEncoding(nn.Module):
    def __init__(self, in_features, num_frequencies=10):
        super().__init__()
        self.in_features = in_features
        self.num_frequencies = num_frequencies
        self.freq_bands = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies)

    def forward(self, x):
        out = [x]
        for freq in self.freq_bands:
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, dim=-1)

# --- Simple Decoder MLP ---
class SimpleDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

from typing import List

class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: List[int],
        out_features: int,
        hidden_layers=1,
        act_func=torch.relu,
        output_act_func=torch.sigmoid,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_layers = hidden_layers
        self.hidden_features = hidden_features

        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_features, hidden_features[0]))
        if hidden_layers > 1:
            for i in range(1, hidden_layers):
                self.layers.append(
                    nn.Linear(hidden_features[i - 1], hidden_features[i])
                )
        self.final_layer = nn.Linear(hidden_features[-1], out_features)

        self.act_func = act_func
        self.output_act_func = output_act_func

    def forward(self, x):
        for _, layer in enumerate(self.layers):
            x = self.act_func(layer(x))
        return self.output_act_func(self.final_layer(x))

class SineLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        is_first: bool = False,
        omega_0: int = 30,
        period: float = 0,
        init_mode: str = "sampling",
        act_func=torch.sin,
        seed=42,
        **kwargs,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.omega_0 = omega_0
        self.is_first = is_first
        self.act_func = act_func
        self.period = period
        self.init_mode = init_mode
        self.bias = bias
        self.seed = seed

        self.group_offsets = [0]
        self.neuron_groups = nn.ModuleList()

        if self.is_first and self.init_mode != "none":
            self.__bandlimit = kwargs.get("bandlimit", omega_0)
            self.__low_range = kwargs.get("low_range", 15)
            self.__perc_low_freqs = kwargs.get("perc_low_freqs", 0.7)

            print(f"Bandlimit: {self.__bandlimit}, Low range: {self.__low_range}, Perc low freqs: {self.__perc_low_freqs}")

            n_freqs = self.out_features - self.in_features
            self.n_low_freqs = int(np.ceil(self.__perc_low_freqs * self.out_features)) - self.in_features
            self.n_high_freqs = n_freqs - self.n_low_freqs

            self.__high_freq_bands = kwargs.get("num_high_freq_bands", 1)
        else:
            num_hidden_groups = kwargs.get("num_hidden_groups", 0)
            if num_hidden_groups > 0:
                neurons_per_group = out_features // num_hidden_groups
                self.group_offsets = [i * neurons_per_group for i in range(num_hidden_groups)]
                for i in range(num_hidden_groups):
                    num_neurons = neurons_per_group
                    if i == num_hidden_groups - 1:
                        num_neurons = out_features - i * neurons_per_group
                    self.neuron_groups.append(nn.Linear(self.in_features, num_neurons, bias=self.bias))
            else:
                self.neuron_groups.append(nn.Linear(self.in_features, self.out_features, bias=self.bias))

        self.init_weights()

    def init_weights(self):
        if self.is_first:
            if self.init_mode == "sampling":
                self.init_periodic_sampling()
            elif self.init_mode == "none":
                print("No initialization for the first layer.")
                with torch.no_grad():
                    self.neuron_groups[0].weight.uniform_(-1 / self.in_features, 1 / self.in_features)
                self.group_offsets.append(self.out_features)
            else:
                raise ValueError(f"Initialization mode {self.init_mode} not recognized.")
        else:
            with torch.no_grad():
                for layer in self.neuron_groups:
                    layer.weight.uniform_(
                        -np.sqrt(6 / self.in_features) / self.omega_0,
                        np.sqrt(6 / self.in_features) / self.omega_0,
                    )
            self.group_offsets.append(self.out_features)

    def init_periodic_sampling(self):
        print("Initializing periodic sampling")
        with torch.no_grad():
            assert self.out_features - self.in_features > 0, f"Must initialize with at least as many frequencies ({self.out_features}) as input dimensions ({self.in_features})."
            
            rng = np.random.default_rng(self.seed)

            # candidate low_Freqs
            low_freq_candidates = np.meshgrid(
                *[np.arange(-self.__low_range if i > 0 else 0, self.__low_range + 1) for i in range(self.in_features)],
                indexing="ij",
            )
            low_freq_candidates = np.stack(low_freq_candidates, axis=-1)
            low_freq_candidates = low_freq_candidates[np.any(low_freq_candidates != 0, axis=-1)]

            # candidate high_Freqs
            step = max(1, int(np.ceil(np.sqrt((self.__bandlimit**2 - self.__low_range**2) / max(1, self.n_high_freqs)))))
            high_freq_candidates = np.meshgrid(
                *[np.arange(-self.__bandlimit if i > 0 else 0, self.__bandlimit + 1, step) for i in range(self.in_features)],
                indexing="ij",
            )
            high_freq_candidates = np.stack(high_freq_candidates, axis=-1)
            high_freq_candidates = high_freq_candidates[~np.all(np.abs(high_freq_candidates) <= self.__low_range, axis=-1)]

            print(f"Low freq candidates: {low_freq_candidates.shape}, High freq candidates: {high_freq_candidates.shape}")

            if self.n_low_freqs >= len(low_freq_candidates):
                print("Fully using low frequency candidates.")
                chosen_low_freqs = low_freq_candidates
                self.n_low_freqs = chosen_low_freqs.shape[0]
                self.n_high_freqs = self.out_features - self.in_features - self.n_low_freqs
            else:
                chosen_low_freqs = low_freq_candidates[rng.choice(len(low_freq_candidates), size=self.n_low_freqs, replace=False)]

            if self.n_high_freqs > 0:
                if self.n_high_freqs >= len(high_freq_candidates):
                    print("Warning: too few high frequency candidates.")
                    chosen_high_freqs = np.tile(high_freq_candidates, (self.n_high_freqs // len(high_freq_candidates) + 1, 1))[:self.n_high_freqs]
                else:
                    chosen_high_freqs = high_freq_candidates[rng.choice(len(high_freq_candidates), size=self.n_high_freqs, replace=False)]
            else:
                chosen_high_freqs = np.empty((0, self.in_features))

            print(f"Low freqs: {self.n_low_freqs}, High freqs: {self.n_high_freqs}")

            # add basis frequency to the chosen low frequencies
            low_freqs = np.concatenate([np.eye(self.in_features), chosen_low_freqs], axis=0)
            self.group_offsets.append(self.n_low_freqs + self.in_features)

            # split the high frequencies neurons into bands
            high_freqs = []
            if self.__high_freq_bands > 1 and len(chosen_high_freqs) > 0:
                cutoff_freqs = np.linspace(self.__low_range, self.__bandlimit + 1, self.__high_freq_bands + 1)
                for i in range(self.__high_freq_bands):
                    band = chosen_high_freqs[
                        (np.abs(chosen_high_freqs).max(axis=-1) >= cutoff_freqs[i]) &
                        (np.abs(chosen_high_freqs).max(axis=-1) < cutoff_freqs[i + 1])
                    ]
                    if len(band) > 0:
                        high_freqs.append(band)
                        self.group_offsets.append(self.group_offsets[-1] + band.shape[0])
            else:
                if len(chosen_high_freqs) > 0:
                    high_freqs = [chosen_high_freqs]
                    self.group_offsets.append(self.group_offsets[-1] + chosen_high_freqs.shape[0])

            for i, freqs in enumerate([low_freqs, *high_freqs]):
                num_neurons = self.group_offsets[i + 1] - self.group_offsets[i]
                self.neuron_groups.append(nn.Linear(self.in_features, num_neurons, bias=True))
                with torch.no_grad():
                    self.neuron_groups[i].weight = nn.Parameter(
                        2 * torch.pi * torch.tensor(freqs, dtype=torch.float32) / self.period,
                        requires_grad=False,
                    )
            print("Initialization done.")

    @property
    def num_neuron_groups(self):
        return len(self.group_offsets) - 1

    @property
    def full_layer_weight(self):
        full_w = torch.cat([ng.weight for ng in self.neuron_groups], dim=0)
        return full_w

    @property
    def full_layer_bias(self):
        full_b = torch.cat([ng.bias for ng in self.neuron_groups], dim=0)
        return full_b

    def forward(self, x, **kwargs):
        if self.is_first and self.init_mode != "none":
            input_masks = kwargs.get("input_masks", None)
            if input_masks is not None:
                assert input_masks.shape[1] == self.num_neuron_groups, f"Number of masks {input_masks.shape[1]} does not match number of neuron groups {self.num_neuron_groups}."
                x = torch.cat([input_masks[:, i].unsqueeze(1) * self.act_func(ng(x)) for i, ng in enumerate(self.neuron_groups)], dim=-1)
            else:
                x = torch.cat([ng(x) for ng in self.neuron_groups], dim=-1)
                x = self.act_func(x)
        else:
            hidden_masks = kwargs.get("hidden_masks", None)
            if hidden_masks is not None:
                assert hidden_masks.shape[1] == self.num_neuron_groups, f"Number of masks {hidden_masks.shape[1]} does not match number of neuron groups {self.num_neuron_groups}."
                x = torch.cat([self.act_func(self.omega_0 * ng(x)) * hidden_masks[:, i].unsqueeze(1) for i, ng in enumerate(self.neuron_groups)], dim=-1)
            else:
                x = torch.cat([self.omega_0 * ng(x) for ng in self.neuron_groups], dim=-1)
                x = self.act_func(x)
        return x

class SASNet(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: List[int],
        hidden_layers: int,
        out_features: int,
        bias=True,
        period=2.0,
        omega_0=30,
        use_masks=False,
        grid=None,
        decoder=None,
        mask_config=None,
        **kwargs,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.out_features = out_features

        self.bias = bias
        self.period = period
        self.omega_0 = omega_0

        self.input_layer = SineLayer(
            in_features=in_features,
            out_features=hidden_features[0],
            is_first=True,
            bias=self.bias,
            omega_0=self.omega_0,
            period=self.period,
            **kwargs,
        )

        middle_layers = []
        masked_hidden_layer_groups = mask_config.get("masked_hidden_layer_groups", None) if mask_config else None
        for i in range(hidden_layers):
            num_hidden_groups = 0
            if masked_hidden_layer_groups is not None:
                num_hidden_groups = masked_hidden_layer_groups[i]

            middle_layers.append(
                SineLayer(
                    in_features=hidden_features[i],
                    out_features=hidden_features[i + 1],
                    is_first=False,
                    bias=self.bias,
                    omega_0=self.omega_0,
                    period=0,
                    num_hidden_groups=num_hidden_groups,
                    **kwargs,
                )
            )
        self.middle_layers = nn.ModuleList(middle_layers)

        self.output_layer = nn.Linear(hidden_features[-1], out_features)
        with torch.no_grad():
            self.output_layer.weight.uniform_(
                -np.sqrt(6 / hidden_features[-1]) / self.omega_0,
                np.sqrt(6 / hidden_features[-1]) / self.omega_0,
            )

        self.use_masks = use_masks
        self.grid = grid
        self.decoder = decoder
        self.mask_config = mask_config or {}

    def mask_generation(self, coords):
        input_masks = None
        all_hidden_masks = []

        feats = self.grid(coords).float()
        alphas = self.decoder(feats)

        offset = 0
        if self.mask_config.get("input_masks", False):
            num_input_masks = 0
            if self.mask_config.get("low_freq_mask", False):
                num_input_masks = self.input_layer.num_neuron_groups
                input_masks = alphas[:, :num_input_masks]
            else:
                num_input_masks = self.input_layer.num_neuron_groups - 1
                low_freq_mask = torch.ones(coords.shape[0], 1, requires_grad=False)  # CPU only
                input_masks = torch.cat([low_freq_mask, alphas[:, :num_input_masks]], dim=1)
            offset = num_input_masks

        if self.mask_config.get("hidden_masks", False):
            masked_hidden_layer_groups = self.mask_config.get("masked_hidden_layer_groups", [0] * len(self.middle_layers))
            for i, layer in enumerate(self.middle_layers):
                if masked_hidden_layer_groups[i] > 0:
                    assert masked_hidden_layer_groups[i] == layer.num_neuron_groups, "Number of hidden neuron groups does not match the number of masks."
                    hidden_masks = alphas[:, offset : offset + layer.num_neuron_groups]
                    all_hidden_masks.append(hidden_masks)
                    offset += layer.num_neuron_groups
                else:
                    all_hidden_masks.append(None)

        return input_masks, all_hidden_masks

    def forward(self, coords):
        input_masks = None
        all_hidden_masks = []

        if self.use_masks:
            input_masks, all_hidden_masks = self.mask_generation(coords)

        coords = coords.clone().detach().requires_grad_(True)
        proj = self.input_layer(coords, input_masks=input_masks)

        if len(all_hidden_masks) > 0:
            assert len(all_hidden_masks) == self.hidden_layers, f"Number of hidden masks {len(all_hidden_masks)} does not match number of hidden layers {self.hidden_layers}."
            for i, layer in enumerate(self.middle_layers):
                proj = layer(proj, hidden_masks=all_hidden_masks[i])
        else:
            for i, layer in enumerate(self.middle_layers):
                proj = layer(proj)

        out = self.output_layer(proj)
        return {
            "model_out": out,
            "model_in": coords,
            "input_masks": input_masks,
            "all_hidden_masks": all_hidden_masks,
        }

# Configuration for SASNet
num_high_freq_bands = 5
mask_config = {
    "input_masks": True,
    "hidden_masks": True,
    "low_freq_mask": False,
    "masked_hidden_layer_groups": [8, 8],
}
decoder_hidden_dims = 32
decoder_output_dims = num_high_freq_bands + sum(mask_config["masked_hidden_layer_groups"])

# Model hyperparameters
bandlimit = 60
low_range = 12
perc_low_freqs = 0.5

# Initialize encoder and decoder
encoder = FourierFeatureEncoding(in_features=n_input_dims, num_frequencies=10)
decoder_input_dim = n_input_dims + 2 * 10 * n_input_dims
decoder = SimpleDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dims, hidden_dim=decoder_hidden_dims)

# Initialize SASNet
print("Creating SASNet model...")
sasnet_model = SASNet(
    in_features=n_input_dims,
    hidden_features=[400, 116, 116],
    hidden_layers=2,
    out_features=n_output_dims,  # Match image channels
    bias=True,
    period=2.0,
    bandlimit=bandlimit,
    low_range=low_range,
    perc_low_freqs=perc_low_freqs,
    num_high_freq_bands=num_high_freq_bands,
    omega_0=43,
    init_mode="sampling",
    use_masks=True,
    grid=encoder,
    decoder=decoder,
    mask_config=mask_config,
)

print(f"SASNet size: {sum(p.numel() for p in sasnet_model.parameters() if p.requires_grad) * 4 / 1024 / 1024:.4f} MB")

# Training setup
from typing import Tuple
from collections import defaultdict
import os
from tqdm.autonotebook import tqdm
import copy
import gc

def gradient(y, x, grad_outputs=None):
    if grad_outputs is None:
        grad_outputs = torch.ones_like(y)
    grad = torch.autograd.grad(y, [x], grad_outputs=grad_outputs, create_graph=True)[0]
    return grad

def cond_mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def image_mse(output, gt, **kwargs):
    return torch.mean((output - gt) ** 2)

def hidden_mask_l1_loss(output, gt, **kwargs):
    all_hidden_masks = kwargs.get("all_hidden_masks", None)
    loss = torch.tensor(0.0).to(output.device)
    if all_hidden_masks is not None:
        for i, mask in enumerate(all_hidden_masks):
            if mask is not None:
                loss += mask.mean()
    return loss

def train_sasnet(
    model: SASNet,
    gt: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_fns: dict,
    img_size: Tuple[int, int],
    num_epochs: int,
    summary_interval: int = 10,
) -> SASNet:
    
    model.train()
    optimizer.zero_grad()

    start_time = time.time()
    pbar = tqdm(range(num_epochs), desc="Training", postfix={"psnr": "nan"})

    coords = make_grid(img_size, center=True) * 0.95
    
    best_loss = float("inf")
    best_state_dict = None
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()

        psnr = None
        losses = defaultdict(float)

        model_out = model(coords)
        output = torch.clamp(model_out["model_out"], -1.0, 1.0)

        total_loss = torch.zeros(1)
        for loss_name, (loss_fn, loss_weight) in loss_fns.items():
            loss = loss_fn(
                output,
                gt,
                input_masks=model_out["input_masks"],
                all_hidden_masks=model_out["all_hidden_masks"],
            )
            losses[loss_name] += loss.item()
            total_loss += loss_weight * loss
        losses["total_loss"] += total_loss.item()

        total_loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        for loss_name, loss_value in losses.items():
            if loss_name == "image_mse":
                psnr = -10 * np.log10(loss_value)

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_state_dict = copy.deepcopy(model.state_dict())

        if epoch % summary_interval == 0:
            psnr_str = f"{psnr:.2f}" if psnr is not None else "nan"
            tqdm.write(f"Epoch {epoch}, Total loss {total_loss.item():.6f}, PSNR {psnr_str}, Time {time.time() - start_time:.2f}s")

        pbar.update(1)
        if psnr is not None:
            pbar.set_postfix(psnr=f"{psnr:.2f}")

    pbar.close()
    model.load_state_dict(best_state_dict)
    return model

# Set up training
loss_fns = {
    "image_mse": (image_mse, 1.0),
    "mask_l1": (hidden_mask_l1_loss, 0.01),  # Small weight for mask regularization
}

optimizer = torch.optim.Adam(sasnet_model.parameters(), lr=1e-4)

print("Starting training...")
print(f"Image shape: {gt.shape}")
print(f"Model output dims: {n_output_dims}")

# Train the model
trained_model = train_sasnet(
    model=sasnet_model,
    gt=gt,
    optimizer=optimizer,
    loss_fns=loss_fns,
    img_size=(sidelength, sidelength),
    num_epochs=50000,
    summary_interval=1000,
)

# Test the trained model
print("Testing trained model...")
with torch.no_grad():
    coords = make_grid((sidelength, sidelength), center=True)
    model_out = trained_model(coords)
    output = torch.clamp(model_out["model_out"], -1.0, 1.0)
    
    # Reshape output to image
    output_img = einops.rearrange(output, "(h w) c -> h w c", h=sidelength, w=sidelength)
    output_img = output_img.cpu().detach().numpy() * 0.5 + 0.5
    
    # Calculate final PSNR
    mse = np.mean((output_img - gt_img) ** 2)
    psnr = -10 * np.log10(mse)
    print(f"Final PSNR: {psnr:.2f}")

# Display results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(gt_img)
axes[0].set_title("Ground Truth")
axes[0].axis('off')

if output_img.shape[-1] == 1:
    axes[1].imshow(output_img[:, :, 0], cmap='gray')
else:
    axes[1].imshow(np.clip(output_img, 0, 1))
axes[1].set_title(f"SASNet Output (PSNR: {psnr:.2f})")
axes[1].axis('off')

# Difference
diff = np.abs(gt_img - output_img)
if diff.shape[-1] == 1:
    axes[2].imshow(diff[:, :, 0], cmap='hot')
else:
    axes[2].imshow(np.mean(diff, axis=-1), cmap='hot')
axes[2].set_title("Absolute Difference")
axes[2].axis('off')

plt.tight_layout()
plt.savefig("SASNetResult.jpg", dpi=300, bbox_inches='tight')
plt.show()

print("Training completed!")

