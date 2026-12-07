from PIL import Image

from lambda_function import prepare_image

tensor = prepare_image(Image.new("RGB", (1024, 1024)))
print("Q2. Target size: {}x{}".format(*tensor.shape[2:]))
