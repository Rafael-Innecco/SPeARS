## This file holds some image manipulation functions that are 
import matplotlib.pyplot as plt
import math
import io
from PIL import Image

def show(image, size=(15,15)):
    fig = plt.figure(figsize=(15,15))

    plt.subplot(1,1,1)
    plt.axis('off')
    plt.imshow(image)

    plt.show()

def show_grid(images, rows, columns, size=(15,15), path=None):
    fig = plt.figure(figsize=(15,15))
    
    for i in range(rows*columns):
        if i >= len(images):
            break

        plt.subplot(rows, columns, i + 1)
        plt.axis('off')
        plt.imshow(images[i])

    print(path)
    if path is None:
        plt.show()
    else:
        plt.savefig(path)

def save_bytes(bytes, path):
    image = Image.open(io.BytesIO(bytes))
    image.save(path)