import torch
import numpy as np

print("""
###############################
####    CUDA INFORMATION   ####
###############################
""")
print("CUDA is available: ", torch.cuda.is_available())
print("CUDA version: ", torch.version.cuda)
print("GPU(s): ", torch.cuda.get_device_name(0))


print("""
###############################
####      DOT PRODUCT      ####
###############################
""")
# Define 1D/2D Numpy array
embedding_1d= np.array([3, 4])
embedding_2d = np.array([[1], [5]])

# Calculate Dot Product
embedding_result = np.dot(embedding_1d, embedding_2d)
print("Dot Product: ", embedding_result)