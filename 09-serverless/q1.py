import onnxruntime as ort

session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
for node in session.get_inputs():
    print("Input:", node.name, node.shape)
print("Q1. Output name:", session.get_outputs()[0].name)
