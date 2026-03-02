from typing import Any, Callable, Tuple, List
import random
import colorsys
import torch
import cv2
import numpy as np


def resize_im(
    im: np.ndarray, method: int = cv2.INTER_NEAREST, rt: float = 1.0
) -> np.ndarray:
    if rt != 1.0:
        im = cv2.resize(im, (0, 0), fx=rt, fy=rt, interpolation=method)
    cuty, cutx = im.shape[0] // 32 * 32, im.shape[1] // 32 * 32
    return im[:cuty, :cutx, :]  # multiples of 32


def array_info(k: str = "", v: np.ndarray = None) -> None:
    print(k, v.shape, v.dtype, v.max(), v.min())


def preprocess_input(
    x: np.ndarray,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
    input_space: str = "RGB",
    channel_wise: bool = False,
) -> np.ndarray:
    """
    Notes:
    1. cv2.cvtColor(x, cv2.COLOR_BGR2RGB) is much faster than
       x[..., ::-1].copy()
    2. The array division (x = x / 255.0) takes ~6 m,
       subtraction (mean = np.array(mean), x = x - mean) takes
       ~5 ms, and (std = np.array(std), x = x / std) takes
       another 6 ms. They are very slow. Instead, I modified
       the script to have faster processing speed.
    3. Re-implemented:
       if NOT channel-wise, standardization takes ~3.3 ms.
       if channel-wise, standardization takes ~6 ms.
       The model inference results looked same. So, decided
       to set channel_wise=False by default.
    """
    if input_space == "BGR":
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    x = np.array(x).astype(np.float32)
    if channel_wise:
        x = x * (1.0 / 255.0)
        x[..., 0] = (x[..., 0] - mean[0]) * (1.0 / std[0])
        x[..., 1] = (x[..., 1] - mean[1]) * (1.0 / std[1])
        x[..., 2] = (x[..., 2] - mean[2]) * (1.0 / std[2])
    else:
        x = (x * (1.0 / 255.0) - mean[0]) * (1.0 / std[0])
    return x


def get_input(
    im: np.ndarray,
    preprocess_fn: Callable = preprocess_input,
    resize_fn: Callable = None,
    use_tensor: bool = True,
    with_org: bool = False,
    input_space: str = "RGB",
) -> Any:
    if resize_fn is not None:
        im = resize_fn(im)
    imemp = preprocess_fn(im, input_space=input_space)
    imemp = imemp.transpose(2, 0, 1).astype("float32")
    imemp = np.expand_dims(imemp, 0)
    if use_tensor:
        if with_org:
            return torch.from_numpy(imemp), im
        return torch.from_numpy(imemp)
    if with_org:
        return imemp, im
    return imemp


def read_input(
    imfile: str,
    preprocess_fn: Callable,
    resize_fn: Callable,
    use_tensor: bool = True,
    with_org: bool = False,
) -> Any:
    im = cv2.imread(imfile)
    return get_input(im, preprocess_fn, resize_fn, use_tensor, with_org)


def one_hot_array(a: np.ndarray) -> np.ndarray:
    """convert 2D array to one-hot encoded 3D array"""
    if len(a.shape) != 2:
        raise ValueError("//E: input array has to be 2D!")

    # the 3d array that will be the one-hot representation
    # a.max() + 1 is the number of labels
    b = np.zeros((a.shape[0], a.shape[1], a.max() + 1))

    # if you visualize this as a stack of layers,
    # where each layer is a sample,
    # this first index selects each layer separately
    layer_idx = np.arange(a.shape[0]).reshape(a.shape[0], 1)

    # this index selects each component separately
    component_idx = np.tile(np.arange(a.shape[1]), (a.shape[0], 1))

    # then we use `a` to select indices according to category label
    b[layer_idx, component_idx, a] = 1

    return b


def apply_mask(
    image: np.ndarray, mask: np.ndarray, color: Tuple, alpha: float = 0.5
) -> np.ndarray:
    """Apply the given binary mask to the image."""
    for c in range(3):
        image[:, :, c] = np.where(
            mask == 1,
            image[:, :, c] * (1 - alpha) + alpha * color[c],
            image[:, :, c],
        )
    return image


def random_colors(N: int, bright: bool = True) -> List[Tuple]:
    """Generate random colors.
    To get visually distinct colors, generate them in HSV space then
    convert to RGB.

    Args:
        N: number of color tuples needed
        bright: bool, bright color or not

    Returns:
        List of color tuples
    """
    brightness = 1.0 if bright else 0.7
    hsv = [(i / N, 1, brightness) for i in range(N)]
    colors = list(map(lambda c: colorsys.hsv_to_rgb(*c), hsv))
    random.shuffle(colors)
    return colors


INST_COLORS = random_colors(40)  # pre-assigned 40 random colors


def show_wz_mask_oi(
    image: np.ndarray,
    masks: np.ndarray,
    channel_ids: List = None,
    channel_colors: List = None,
) -> np.ndarray:
    """Apply colored masks to image. Assume classid-0 is background

    Args:
        image: example image
        masks: stacked binary masks in shape of Classes x H x W
        channel_ids: list of class index corresponding to mask channels where
            one-hot mask will be extracted
        class_names: list of class name strings corresponding to channel_ids
    """
    if len(masks.shape) == 2:
        masks = one_hot_array(masks)
    if channel_ids is None:
        channel_ids = list(range(masks.shape[-1]))

    if channel_colors is None:
        channel_colors = INST_COLORS
    if len(channel_ids) > len(channel_colors):
        raise ValueError("//E: insufficient color defined!")

    masked_image = image.astype(np.uint32).copy()
    for cid, cnid in enumerate(channel_ids):
        color = channel_colors[cid]
        mask = masks[cnid]
        masked_image = apply_mask(masked_image, mask, color)

    return masked_image.astype(np.uint8)
