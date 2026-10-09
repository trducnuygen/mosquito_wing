import cv2
import numpy as np
from rembg import remove
import skimage as ski
import torch
import torchvision
from PIL import Image

def remove_bg_and_rotate(image, bg_session):
    # Remove the background (transparent background)
    image_rembg = remove(image, bgcolor=(0, 0, 0, -1), session=bg_session)
    # image_rembg = image
    mask = np.asarray(image_rembg)[:, :, 3] > 10  # Mask where alpha > 10

    # Apply the mask to the image to retain only foreground
    image_masked = image_rembg * np.dstack([mask] * 4)

    # Get orientation from region properties
    properties = ski.measure.regionprops_table(ski.measure.label(mask), properties=("axis_major_length", "orientation"))
    angle = -(properties["orientation"][np.argmax(properties["axis_major_length"])] * (180 / np.pi) + 90)
    angle = angle + 180 if angle < -90 else angle  # Normalize the angle to a valid range

    if abs(angle) > 5:  # 5 degree threshold
        rotated_image = ski.transform.rotate(image_rembg, angle, resize=True, mode='constant', 
                                            cval=0, preserve_range=True)
        rotated_mask = ski.transform.rotate(mask, angle, resize=True, mode='constant', 
                                        cval=0, preserve_range=True)
    else:
        rotated_image = image_rembg
        rotated_mask = mask

    # Rotate the image and mask based on the calculated angle
    rotated_image = ski.transform.rotate(image_masked, angle, resize=False, mode='edge', preserve_range=True)
    rotated_mask = ski.transform.rotate(mask, angle, resize=False, mode='edge', preserve_range=True)

    # Remove empty rows and columns (crop the image to the non-empty region)
    rows = np.any(rotated_mask, axis=1)
    cols = np.any(rotated_mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Crop the image and mask to the bounding box of non-empty regions
    image_cropped = rotated_image[rmin:rmax, cmin:cmax]
    mask_cropped = rotated_mask[rmin:rmax, cmin:cmax]

    # Return the cropped image and mask (exclude alpha channel from the image)
    return image_cropped[:, :, :3], mask_cropped


def CLAHE_transform2(image, clip_limit=0.5, nbins=32):
    # Convert image to grayscale and apply CLAHE
    equalized_img = ski.exposure.equalize_adapthist(np.mean(image, axis=-1), clip_limit=clip_limit, nbins=nbins)
    equalized_img = ski.filters.median(equalized_img, ski.morphology.disk(1))
    return torch.tensor(equalized_img, dtype=torch.float32)


def pad_and_resize(image, im_size):
    # Pad the image to make it square, with the longer dimension being the target size
    height, width = image.shape[:2]
    max_dim = max(height, width)
    pad_height = (max_dim - height) // 2
    pad_width = (max_dim - width) // 2
    image_padded = torch.nn.functional.pad(image, (pad_width, pad_width, pad_height, pad_height), mode='constant', value=0)

    # Resize the image to 512x512, then crop to the desired region
    image_resized = torchvision.transforms.functional.resize(image_padded.unsqueeze(0), (im_size, im_size)).numpy()[0]
    # return image_resized[128:384, :]
    return image_resized

def pad_and_resize2(image, im_size):
    # Pad the image to make it square, with the longer dimension being the target size
    height, width = image.shape[:2]
    max_dim = max(height, width)
    pad_height = (max_dim - height) // 2
    pad_width = (max_dim - width) // 2

    image_chw = image.permute(2, 0, 1) if isinstance(image, torch.Tensor) else torch.tensor(image).permute(2, 0, 1)
    
    # Pad: (left, right, top, bottom, front, back) - but we only pad spatial dims
    # Actually for (C, H, W), padding is (left, right, top, bottom) applied to last 2 dims
    image_padded = torch.nn.functional.pad(
        image_chw,
        (pad_width, pad_width, pad_height, pad_height),
        mode='constant',
        value=0
    )
    
    # Add batch dimension and resize: (C, H, W) -> (1, C, H, W)
    image_resized = torchvision.transforms.functional.resize(
        image_padded.unsqueeze(0),
        (im_size, im_size)
    )[0]  # Remove batch dim: (1, C, H, W) -> (C, H, W)
    
    # Move channels back: (C, H, W) -> (H, W, C)
    image_resized = image_resized.permute(1, 2, 0).numpy()
    
    # Crop to the desired region
    # return image_resized[128:384, :]
    return image_resized

def image_preprocessing_pipeline(file_path):
    # Load image
    im = Image.open(file_path.replace('small_wing', 'Culicidae'))
    im = np.asarray(im)

    # Remove background, rotate the image, and get the mask
    image, mask = remove_bg_and_rotate(im)

    image = pad_and_resize2(torch.tensor(image, dtype=torch.float32)/255)
    mask = pad_and_resize(torch.tensor(mask))

    # # Apply the mask to remove background from image
    # image[~mask] = 0

    # # Pad and resize the image to the specified size
    # image = pad_and_resize(image)

    # Transform the image to a PyTorch tensor
    return torch.tensor(image, dtype=torch.float32)
