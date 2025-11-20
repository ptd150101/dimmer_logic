from typing import List, Any, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from app.core.constants import (
    DEFAULT_OVERLAP,
    ZERO_VALUE,
    DEFAULT_PATCH_SIZE
)


def padding_image(image: np.array, patch_size: int, overlap: float = DEFAULT_OVERLAP):
    h, w = image.shape

    stride = int(patch_size * (1 - overlap))

    pad_h = (stride - (h - patch_size) % stride) % stride
    pad_w = (stride - (w - patch_size) % stride) % stride

    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=ZERO_VALUE)
    return padded


def extract_patches(image: np.array, patch_size: int, overlap: float = DEFAULT_OVERLAP):
    assert 0 <= overlap < 1
    padded = padding_image(image, patch_size, overlap)
    h, w = padded.shape
    stride = int(patch_size * (1 - overlap))

    tiles = []
    positions = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            tile = padded[y:y + patch_size, x:x + patch_size]
            tiles.append(tile)
            positions.append((x, y))
    return tiles, positions


def extract_patche_position(image: np.array, patch_size: int, overlap: float = DEFAULT_OVERLAP):
    assert 0 <= overlap < 1
    padded = padding_image(image, patch_size, overlap)
    h, w = padded.shape
    stride = int(patch_size * (1 - overlap))
    positions = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            positions.append((x, y))
    return positions


def reconstruct_patches(
        tiles: np.ndarray,
        positions: List[Any],
        image_shape: Tuple[int, int],
        tile_size=DEFAULT_PATCH_SIZE,
        overlap=DEFAULT_OVERLAP):
    h, w = image_shape
    stride = int(tile_size * (1 - overlap))

    pad_h = (stride - (h - tile_size) % stride) % stride
    pad_w = (stride - (w - tile_size) % stride) % stride
    padded_h = h + pad_h
    padded_w = w + pad_w

    recon_image = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight_mask = np.zeros((padded_h, padded_w), dtype=np.float32)

    for tile, (x, y) in zip(tiles, positions):
        recon_image[y:y + tile_size, x:x + tile_size] += tile
        weight_mask[y:y + tile_size, x:x + tile_size] += 1.0

    weight_mask[weight_mask == 0] = 1.0
    recon_image /= weight_mask

    recon_image = recon_image[:h, :w]
    return recon_image


def calculate_padding(h: int, w: int, patch_size: int, stride: int) -> Tuple[int, int, int, int]:
    """
    Tính toán padding cần thiết để đảm bảo ảnh được bao phủ hoàn toàn.
    Returns:
        Tuple padding theo format (pad_left, pad_right, pad_top, pad_bottom) cho F.pad
    """
    pad_h = (stride - (h - patch_size) % stride) % stride
    pad_w = (stride - (w - patch_size) % stride) % stride
    return 0, pad_w, 0, pad_h


def get_num_patches(h: int, w: int, patch_size: int, stride: int) -> Tuple[int, int]:
    """Tính số patches theo chiều cao và rộng sau khi padding."""
    padding = calculate_padding(h, w, patch_size, stride)
    h_padded = h + padding[3]
    w_padded = w + padding[1]
    num_patches_h = (h_padded - patch_size) // stride + 1
    num_patches_w = (w_padded - patch_size) // stride + 1
    return num_patches_h, num_patches_w


def extract_patches_torch(
        image_tensor: torch.Tensor,
        patch_size: int,
        overlap: float = DEFAULT_OVERLAP,
        return_positions: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    assert 0 <= overlap < 1, f"Overlap must be in [0, 1), got {overlap}"

    original_shape = image_tensor.shape
    if len(original_shape) == 2:
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    elif len(original_shape) == 3:
        image_tensor = image_tensor.unsqueeze(0)
    elif len(original_shape) != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {len(original_shape)}D")

    b, c, h, w = image_tensor.shape
    stride = max(1, int(patch_size * (1 - overlap)))

    if patch_size > h or patch_size > w:
        raise ValueError(f"Patch size {patch_size} cannot be larger than image dimensions ({h}, {w})")

    # Tính toán và áp dụng padding
    padding = calculate_padding(h, w, patch_size, stride)
    padded_image = F.pad(image_tensor, padding, mode='constant', value=0)

    # Trích xuất patches bằng unfold
    patches = F.unfold(padded_image, kernel_size=patch_size, stride=stride)
    patches = patches.transpose(1, 2)  # (B, num_patches, C*patch_size*patch_size)

    if not return_positions:
        return patches

    # Tính toán positions nếu cần
    _, _, h_padded, w_padded = padded_image.shape
    y_coords = torch.arange(0, h_padded - patch_size + 1, stride, device=image_tensor.device)
    x_coords = torch.arange(0, w_padded - patch_size + 1, stride, device=image_tensor.device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    positions = torch.stack([yy.flatten(), xx.flatten()], dim=1)

    return patches, positions


def reconstruct_patches_torch(
        patches: torch.Tensor,
        image_shape: Tuple[int, int],
        patch_size: int,
        overlap: float = DEFAULT_OVERLAP
) -> torch.Tensor:
    """
    Tái tạo ảnh từ patches với weighted averaging để xử lý overlap.
    """
    assert 0 <= overlap < 1, f"Overlap must be in [0, 1), got {overlap}"

    b, num_patches, patch_dim = patches.shape
    h_orig, w_orig = image_shape
    c = patch_dim // (patch_size * patch_size)
    assert c * patch_size * patch_size == patch_dim, "Invalid patch dimensions"

    stride = max(1, int(patch_size * (1 - overlap)))

    # Tính toán kích thước sau padding
    padding = calculate_padding(h_orig, w_orig, patch_size, stride)
    h_padded = h_orig + padding[3]
    w_padded = w_orig + padding[1]

    # Transpose patches back to unfold format
    patches = patches.transpose(1, 2)

    # Tạo divisor (thay cho weight_mask) để chuẩn hóa
    device = patches.device
    divisor_patches = torch.ones((b, c * patch_size * patch_size, num_patches), device=device)

    # Reconstruct image và divisor
    output_size = (h_padded, w_padded)
    kernel_size = patch_size

    recon_image_padded = F.fold(patches, output_size=output_size, kernel_size=kernel_size, stride=stride)
    divisor = F.fold(divisor_patches, output_size=output_size, kernel_size=kernel_size, stride=stride)

    # Tránh chia cho 0
    divisor = torch.clamp(divisor, min=1.0)
    recon_image_padded /= divisor

    # Crop về kích thước gốc
    return recon_image_padded[:, :, :h_orig, :w_orig]
