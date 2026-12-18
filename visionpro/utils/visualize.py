
import matplotlib.pyplot as plt
import numpy as np


def show_image(image, title="Image", cmap=None):
    """Display a single image."""

    if image is None:
        raise ValueError("Input image is empty.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    plt.figure(figsize=(8, 6))

    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        display_image = image[:, :, ::-1]
        plt.imshow(display_image)

    elif image.ndim == 2:
        plt.imshow(image, cmap=cmap or "gray")

    else:
        raise ValueError("Expected a grayscale or BGR image.")

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def compare_images(original, processed, titles=None):
    """Display original and processed images side by side."""

    if original is None or processed is None:
        raise ValueError("Input images cannot be empty.")

    if not isinstance(original, np.ndarray) or not isinstance(processed, np.ndarray):
        raise TypeError("Inputs must be NumPy arrays.")

    if original.size == 0 or processed.size == 0:
        raise ValueError("Input images cannot be empty.")

    if original.ndim not in (2, 3) or processed.ndim not in (2, 3):
        raise ValueError("Expected grayscale or color images.")

    if titles is None:
        titles = ("Original Image", "Processed Image")

    if len(titles) != 2:
        raise ValueError("titles must contain exactly two values.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, image, title in zip(
        axes,
        (original, processed),
        titles
    ):
        if image.ndim == 3:
            if image.shape[2] != 3:
                raise ValueError("Expected three-channel BGR images.")

            ax.imshow(image[:, :, ::-1])

        else:
            ax.imshow(image, cmap="gray")

        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
