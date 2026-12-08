#!/usr/bin/env python
# coding: utf-8

# In[1]:
import skimage
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
import cv2
from scipy import io
from tqdm.auto import tqdm
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as models
import torch.optim.lr_scheduler as lr_scheduler
from modules import utils
from modules.models import INR

# In[9]:
parser = argparse.ArgumentParser(description='STAF image representation')

# Shared Parameters
parser.add_argument('--input',type=str, default='cameraman.png', help='Input image path')
parser.add_argument('--inr_model',type=str, default='staf', help='[gauss, mfn, relu, siren, wire, wire2d, ffn, incode, finer, staf]')
parser.add_argument('--lr',type=float, default=1e-3, help='Learning rate')
parser.add_argument('--using_schedular', type=bool, default=True, help='Whether to use schedular')
parser.add_argument('--scheduler_b', type=float, default=0.05, help='Learning rate scheduler')
parser.add_argument('--maxpoints', type=int, default=64*64, help='Batch size')
parser.add_argument('--niters', type=int, default=4, help='Number if iterations')
parser.add_argument('--tau', type=int, default=10, help='Tau value (Number of frequencies) for STAF.')
parser.add_argument('--steps_til_summary', type=int, default=1, help='Number of steps till summary visualization')

# INCODE Parameters
parser.add_argument('--a_coef',type=float, default=0.1993, help='a coeficient')
parser.add_argument('--b_coef',type=float, default=0.0196, help='b coeficient')
parser.add_argument('--c_coef',type=float, default=0.0588, help='c coeficient')
parser.add_argument('--d_coef',type=float, default=0.0269, help='d coeficient')

args = parser.parse_args(args=[])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ## Loading Data
# In[10]:
im = utils.normalize(plt.imread(args.input).astype(np.float32), True)
im = cv2.resize(im, None, fx=1, fy=1, interpolation=cv2.INTER_AREA)

# CRITICAL FIX: Get actual dimensions from the processed image
H, W, channels = im.shape
print(f'Actual H, W after processing: {H}, {W}, channels: {channels}')

# Verify the image format is correct
if len(im.shape) == 2:  # Grayscale image
    im = np.stack([im, im, im], axis=-1)  # Convert to RGB
    channels = 3
elif im.shape[-1] == 4:  # RGBA image  
    im = im[:, :, :3]  # Remove alpha channel
    channels = 3

# Update H, W, channels after any format corrections
H, W, channels = im.shape
print(f'Final dimensions: H={H}, W={W}, channels={channels}')

# ## Defining Model
# ### Defining desired Positional Encoding
# In[11]:
# Frequency Encoding
pos_encode_freq = {'type':'frequency', 'use_nyquist': True, 'mapping_input': int(max(H, W)/3)}

# Gaussian Encoding
pos_encode_gaus = {'type':'gaussian', 'scale_B': 10, 'mapping_input': 256}

# No Encoding
pos_encode_no = {'type': None}

# ### Model Configureations
# In[12]:
if args.inr_model == 'incode':
    ### INCODE Harmonizer Configurations
    MLP_configs={'task': 'image',
              'model': 'resnet34',
              'truncated_layer':5,
              'in_channels': 64,
              'hidden_channels': [64, 32, 4],
              'mlp_bias':0.3120,
              'activation_layer': nn.SiLU,
              'GT': torch.tensor(im).to(device)[None,...].permute(0, 3, 1, 2)
              }
    
    ### Model Configurations
    model = INR(args.inr_model).run(in_features=2,
                                  out_features=3,
                                  hidden_features=256,
                                  hidden_layers=3,
                                  first_omega_0=30.0,
                                  hidden_omega_0=30.0,
                                  pos_encode_configs=pos_encode_no,
                                  MLP_configs = MLP_configs
                                ).to(device)
    
elif args.inr_model == 'finer':
    model = INR(args.inr_model).run(in_features=2,
                                out_features=3, 
                                hidden_features=256,
                                hidden_layers=3,
                                first_omega_0=30.0,
                                hidden_omega_0=30.0,
                                first_bias_scale=5.0,
                               ).to(device)
elif args.inr_model == 'wire':
    model = INR(args.inr_model).run(
        in_features=2,
        hidden_features=300,
        hidden_layers=3,
        out_features=3,
        first_omega_0=30,
        hidden_omega_0=30,
        sigma=10.0,
        wire_type='complex',
        pos_encode_configs=pos_encode_no
    ).to(device)
elif args.inr_model == 'mfn':
    model = INR(args.inr_model).run(
        in_features=2,
        out_features=3,
        hidden_features=256,
        hidden_layers=3,
        pos_encode_configs=pos_encode_no
    ).to(device)
elif args.inr_model == 'gauss':
    model = INR(args.inr_model).run(
        in_features=2,
        out_features=3,
        hidden_features=256,
        hidden_layers=3,
        sigma=10,
        pos_encode_configs=pos_encode_no
    ).to(device)
elif args.inr_model == 'relu':
    model = INR(args.inr_model).run(in_features=2,
                               out_features=3,
                               hidden_features=256,
                               hidden_layers=3,
                               pos_encode_configs=pos_encode_freq
                        ).to(device)
elif args.inr_model == 'staf':
      model = INR(args.inr_model).run(in_features=2,
                                      out_features=3,
                                      hidden_features=256,
                                      hidden_layers=3,
                                      first_omega_0=30.0*2,
                                      hidden_omega_0=30.0,
                                      tau=args.tau
                                    ).to(device)
else:
    ### Model Configurations
      model = INR(args.inr_model).run(in_features=2,
                                      out_features=3,
                                      hidden_features=256,
                                      hidden_layers=3,
                                      first_omega_0=30.0,
                                      hidden_omega_0=30.0
                                    ).to(device)

# ## Training Code
# In[13]:
# Optimizer setup
if args.inr_model == 'wire':
    args.lr = args.lr * min(1, args.maxpoints / (H * W))
optim = torch.optim.Adam(lr=args.lr, params=model.parameters())
scheduler = lr_scheduler.LambdaLR(optim, lambda x: args.scheduler_b ** min(x / args.niters, 1))

# Initialize lists for PSNR and MSE values
psnr_values = []
mse_values = []
mse_array = torch.zeros(args.niters, device=device)

# Initialize best loss value as positive infinity
best_loss = torch.tensor(float('inf'))

# Generate coordinate grid with correct dimensions
coords = utils.get_coords(H, W, dim=2)[None, ...]

# Convert input image to tensor with correct reshaping
gt = torch.tensor(im).reshape(H * W, channels)[None, ...].to(device)
print(f'GT tensor shape: {gt.shape}')

# Initialize a tensor for reconstructed data
rec = torch.zeros_like(gt)
print(f'Rec tensor shape: {rec.shape}')

# In[ ]:
for step in tqdm(range(args.niters)):
    # Randomize the order of data points for each iteration
    indices = torch.randperm(H*W)
    
    # Process data points in batches
    for b_idx in range(0, H*W, args.maxpoints):
        b_indices = indices[b_idx:min(H*W, b_idx+args.maxpoints)]
        b_coords = coords[:, b_indices, ...].to(device)
        b_indices = b_indices.to(device)
        
        # Calculate model output
        if args.inr_model == 'incode':
            model_output, coef = model(b_coords)
        else:
            model_output = model(b_coords)
        
        # Update the reconstructed data
        with torch.no_grad():
            rec[:, b_indices, :] = model_output
        
        # Calculate the output loss
        output_loss = ((model_output - gt[:, b_indices, :])**2).mean()
        
        if args.inr_model == 'incode':
            # Calculate regularization loss for 'incode' model
            a_coef, b_coef, c_coef, d_coef = coef[0]
            reg_loss = args.a_coef * torch.relu(-a_coef) + \
                       args.b_coef * torch.relu(-b_coef) + \
                       args.c_coef * torch.relu(-c_coef) + \
                       args.d_coef * torch.relu(-d_coef)
            # Total loss for 'incode' model
            loss = output_loss + reg_loss
        else:
            # Total loss for other models
            loss = output_loss
        
        # Perform backpropagation and update model parameters
        optim.zero_grad()
        loss.backward()
        optim.step()
    
    # Calculate PSNR
    with torch.no_grad():
        mse_array[step] = ((gt - rec)**2).mean().item()
        psnr = -10*torch.log10(mse_array[step])
        psnr_values.append(psnr.item())
        
    # Adjust learning rate using a scheduler if applicable
    if args.using_schedular:
        if args.inr_model == 'incode' and 30 < step:
            scheduler.step()
        else:
            scheduler.step()
    
    # Prepare reconstructed image for visualization - FIXED
    imrec = rec[0, ...].reshape(H, W, channels).detach().cpu().numpy()
    
    # Check if the current iteration's loss is the best so far
    if (mse_array[step] < best_loss) or (step == 0):
        best_loss = mse_array[step]
        best_img = imrec
        best_img = (best_img - best_img.min()) / (best_img.max() - best_img.min())
    
    # Display intermediate results at specified intervals
    if step % args.steps_til_summary == 0:
        print("Epoch: {} | Total Loss: {:.5f} | PSNR: {:.4f}".format(step,
                                                                     mse_array[step].item(),
                                                                     psnr.item()))
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(6, 6))
        axes[0].set_title('Ground Truth')
        axes[0].imshow(im)
        axes[0].axis('off')
        axes[1].set_title('Reconstructed')
        axes[1].imshow(best_img)
        axes[1].axis('off')
        plt.show()

# Print maximum PSNR achieved during training
print('--------------------')
print('Max PSNR:', max(psnr_values))
print('--------------------')

# In[ ]:
# Prepare final reconstructed image - FIXED
final_rec = rec[0, ...].reshape(H, W, channels).detach().cpu().numpy()
final_rec = (final_rec - final_rec.min()) / (final_rec.max() - final_rec.min())  # Normalize to [0,1]

# Prepare ground truth image (assuming 'im' is your original ground truth image)
gt_image = im  # Use the original image if already normalized

# Calculate absolute difference
diff_image = np.abs(final_rec - gt_image)

# Calculate MSE and PSNR for final result
final_mse = np.mean((final_rec - gt_image) ** 2)
final_psnr = -10 * np.log10(final_mse) if final_mse > 0 else float('inf')

# Create comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle(f'Final Training Results (PSNR: {final_psnr:.2f} dB)', fontsize=16)

# Ground Truth
axes[0, 0].imshow(gt_image)
axes[0, 0].set_title('Ground Truth', fontsize=14)
axes[0, 0].axis('off')

# Final Reconstruction
axes[0, 1].imshow(final_rec)
axes[0, 1].set_title('Final Reconstruction', fontsize=14)
axes[0, 1].axis('off')

# Absolute Difference
im_diff = axes[1, 0].imshow(diff_image, cmap='hot')
axes[1, 0].set_title('Absolute Difference', fontsize=14)
axes[1, 0].axis('off')
plt.colorbar(im_diff, ax=axes[1, 0], fraction=0.046, pad=0.04)

# PSNR Progress
axes[1, 1].plot(psnr_values)
axes[1, 1].set_title('PSNR Progress', fontsize=14)
axes[1, 1].set_xlabel('Iteration')
axes[1, 1].set_ylabel('PSNR (dB)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(y=final_psnr, color='r', linestyle='--', alpha=0.7, label=f'Final: {final_psnr:.2f} dB')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Save the comprehensive figure
plt.savefig('final_reconstruction_results.png', dpi=300, bbox_inches='tight')
print(f'Comprehensive results saved to: final_reconstruction_results.png')

# Save individual images
plt.figure(figsize=(8, 8))
plt.imshow(gt_image)
plt.title('Ground Truth', fontsize=16)
plt.axis('off')
plt.savefig('ground_truth.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(final_rec)
plt.title(f'Final Reconstruction (PSNR: {final_psnr:.2f} dB)', fontsize=16)
plt.axis('off')
plt.savefig('final_reconstruction.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8, 8))
plt.imshow(diff_image, cmap='hot')
plt.title('Absolute Difference', fontsize=16)
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.savefig('difference_map.png', dpi=300, bbox_inches='tight')
plt.close()

# Save PSNR progress plot
plt.figure(figsize=(10, 6))
plt.plot(psnr_values, linewidth=2)
plt.title('PSNR Progress During Training', fontsize=16)
plt.xlabel('Iteration', fontsize=14)
plt.ylabel('PSNR (dB)', fontsize=14)
plt.grid(True, alpha=0.3)
plt.axhline(y=final_psnr, color='r', linestyle='--', alpha=0.7, label=f'Final: {final_psnr:.2f} dB')
plt.legend(fontsize=12)
plt.savefig('psnr_progress.png', dpi=300, bbox_inches='tight')
plt.close()

# Save training statistics to text file
with open('training_results.txt', 'w') as f:
    f.write('='*50 + '\n')
    f.write('FINAL RECONSTRUCTION STATISTICS\n')
    f.write('='*50 + '\n')
    f.write(f'Final MSE: {final_mse:.6f}\n')
    f.write(f'Final PSNR: {final_psnr:.2f} dB\n')
    f.write(f'Maximum PSNR during training: {max(psnr_values):.2f} dB\n')
    f.write(f'Mean absolute error: {np.mean(diff_image):.6f}\n')
    f.write(f'Max absolute error: {np.max(diff_image):.6f}\n')
    f.write(f'Total training iterations: {len(psnr_values)}\n')
    f.write('='*50 + '\n')

# Save PSNR values as CSV
import csv
with open('psnr_values.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Iteration', 'PSNR'])
    for i, psnr in enumerate(psnr_values):
        writer.writerow([i, psnr])

print('Individual images saved:')
print('  - ground_truth.png')
print('  - final_reconstruction.png') 
print('  - difference_map.png')
print('  - psnr_progress.png')
print('Training statistics saved to: training_results.txt')
print('PSNR values saved to: psnr_values.csv')

print('FINAL RECONSTRUCTION STATISTICS')
print('='*50)
print(f'Final MSE: {final_mse:.6f}')
print(f'Final PSNR: {final_psnr:.2f} dB')
print(f'Maximum PSNR during training: {max(psnr_values):.2f} dB')
print(f'Mean absolute error: {np.mean(diff_image):.6f}')
print(f'Max absolute error: {np.max(diff_image):.6f}')
print('='*50)

# Alternative: Side-by-side comparison only
def plot_side_by_side():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(gt_image)
    axes[0].set_title('Ground Truth', fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(final_rec)
    axes[1].set_title(f'Reconstruction (PSNR: {final_psnr:.2f} dB)', fontsize=14)
    axes[1].axis('off')
    
    diff_plot = axes[2].imshow(diff_image, cmap='hot')
    axes[2].set_title('Absolute Difference', fontsize=14)
    axes[2].axis('off')
    plt.colorbar(diff_plot, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.savefig('side_by_side_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print('Side-by-side comparison saved to: side_by_side_comparison.png')

# Uncomment to use the side-by-side version instead:
# plot_side_by_side()

# # Convergance Rate
# In[15]:
font = {'font': 'Times New Roman', 'size': 12}
plt.figure()
plt.plot(np.arange(len(psnr_values[:-1])), psnr_values[:-1], label = f"{(args.inr_model).upper()}")
plt.xlabel('# Epochs', fontdict=font)
plt.ylabel('PSNR (dB)', fontdict=font)
plt.title('Image Representation', fontdict={'family': 'Times New Roman', 'size': 12, 'weight': 'bold'})
plt.legend()
plt.grid(True, color='lightgray')
plt.savefig('error.png', dpi=300, bbox_inches='tight')
plt.show()

font = {'font': 'Times New Roman', 'size': 12}
plt.figure()
plt.plot(np.arange(len(mse_array)), mse_array.cpu().numpy(), label = f"{(args.inr_model).upper()}")
plt.xlabel('# Epochs', fontdict=font)
plt.ylabel('MSE', fontdict=font)
plt.title('Image Representation - MSE', fontdict={'family': 'Times New Roman', 'size': 12, 'weight': 'bold'})
plt.legend()
plt.grid(True, color='lightgray')
plt.savefig('mse_error.png', dpi=300, bbox_inches='tight')
plt.show()