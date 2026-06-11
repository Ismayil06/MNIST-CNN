import pickle
import mnist_loader
from network import Network
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
net = Network([784, 30, 30, 10])
print(
    "Starting the training..."
)
net.SGD(training_data, 30, 10, 3.0, test_data=test_data)
print(
    "Training finished."
)
with open("trained_net.pkl", "wb") as file:
    pickle.dump(net, file)
