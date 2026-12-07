from pathlib import Path

base = Path("Dockerfile").read_text().split()[1].split("@")[0]
print("Q5. Base image:", base)
