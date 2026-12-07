from PIL import Image

from lambda_function import prepare_image

tensor = prepare_image(Image.open("sample.jpeg").convert("RGB"))
print(f"Q3. First normalized R value: {tensor[0, 0, 0, 0]:.3f}")
