# Simple Neural Network with PyTorch    
  
This repository contains the implementation of a simple neural network that can classify numbers in a image.

-----------------------------
## About dataset

I used the standard MNIST dataset.
Using torchvision.datasets.MNIST, i downloaded two separate sets: a training set with 60,000 images and a test set with 10,000 images. Keeping them separate is crucial to honestly evaluate our model's performance.  
We transformed the data: We applied ToTensor(), which converted the images from a standard image format into PyTorch's fundamental data structure: the tensor.  
I wrapped our datasets in DataLoader. This is a powerful utility that automatically handles key tasks for us:
- Batching: It feeds the data to the model in small groups (we used a batch_size of 64) instead of all at once. This makes the training process more stable and memory-efficient.  
- Shuffling: It shuffles the training data at the beginning of each training cycle (epoch) to ensure the model doesn't learn the order of the data.
   
-------
## Designing the Neural Network model 

Next, I designed the "brain" of our operation. I chose a simple but effective architecture called a Multi-Layer Perceptron (MLP) or a Fully-Connected Network.  
I created a class NeuralNetwork: All models in PyTorch are classes that inherit from torch.nn.Module.
We defined the layers: Inside our class, i defined the sequence of layers the data would pass through:  
- A Flatten layer: This layer's only job is to unroll the 2D image (28x28 pixels) into a 1D vector (784 elements). This is necessary because our Linear layers expect a 1D input.  
- Two Linear (fully-connected) layers with ReLU activation functions. These are the core learning components of the network. They analyze the input vector to find patterns.  

A final Linear layer with 10 outputs—one for each possible digit (0 through 9). This layer produces the final scores for each digit.

-----------------------------------
## Training the model 
 
This is where the model actually learns. We created a training loop that ran for a set number of epochs (we chose 5).  
An epoch is one full pass through the entire training dataset.
In each epoch, our training loop performed these critical steps over and over for each batch of data:  
- Forward Pass: I fed a batch of images to the model to get its predictions (logits).
- Calculate Loss: I compared the model's predictions to the true labels using a loss function (nn.CrossEntropyLoss). The loss is a number that measures how wrong the model's predictions are. The goal of training is to minimize this number.
- Backward Pass (Backpropagation): I used loss.backward() to automatically calculate the gradients—this tells us how much each weight in the model contributed to the overall loss.


Update Weights: I used an optimizer (torch.optim.Adam) to slightly adjust the model's weights in the direction that would reduce the loss, using the gradients calculated in the previous step (optimizer.step()).
We also created a test loop that ran after each epoch to check the model's accuracy on the test data, ensuring it was learning to generalize and not just memorize the training data.

-----------------------
## Testing the Model on Examples

After the model was trained, we wanted to see it in action. We wrote a separate testing script to: 

Set the model to evaluation mode: We used model.eval() to turn off training-specific features like dropout.
- Pick a random image: We selected a single, random image from our test set.
- Make a prediction: We passed the image through the trained model.
- Interpret the results: We converted the model's raw output (logits) into probabilities using a softmax function. This showed us the model's confidence for each digit.
- Display the outcome: We showed the image, the model's prediction, and the true label. We also printed a "Correct!" or "Incorrect!" verdict and the list of probabilities for a detailed analysis.