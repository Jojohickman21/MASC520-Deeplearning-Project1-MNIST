import mnist_loader
import network
import matplotlib.pyplot as plt

training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
training_data = list(training_data)
test_data = list(test_data)
net = network.Network([784, 30, 10])
net2 = network.Network([784, 30, 30, 10])
net3 = network.Network([784, 30, 30, 30, 10])
results = net.SGD(training_data, 30, 100, 3.0, test_data=test_data)
results2 = net2.SGD(training_data, 30, 100, 3.0, test_data=test_data)
results3 = net3.SGD(training_data, 30, 100, 3.0, test_data=test_data)
epoch_num1, score1 = zip(*results)
epoch_num2, score2 = zip(*results2)
epoch_num3, score3 = zip(*results3)
plt.figure(figsize=(10,7))
plt.title("Impact of Number of Hidden Layers on Accuracy over Epochs")
plt.grid(True)
plt.plot(epoch_num1, score1, label = "1 hidden layer")
plt.plot(epoch_num2, score2, label = "2 hidden layers")
plt.plot(epoch_num3, score3, label = "3 hidden layers")
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.show()

