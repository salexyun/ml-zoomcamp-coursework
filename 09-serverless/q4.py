from lambda_function import download_image, prepare_image, session

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
output = session.run(["output"], {"input": prepare_image(download_image(SAMPLE_URL))})[0]
print(f"Q4. Probability: {output.item():.3f}")
