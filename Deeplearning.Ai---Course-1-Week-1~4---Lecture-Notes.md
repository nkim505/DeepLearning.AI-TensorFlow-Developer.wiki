# Contents
Course 1. Week 1.
Course 1. Week 2.
Course 1. Week 3.
Course 1. Week 4.


# Course 1. Week 1.

# Course 1. Week 2.

```python
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
```
<br>

>Using a number is a first step in avoiding bias -- instead of labeling it with words in a specific language and excluding people who don’t speak that language! You can learn more about bias and techniques to avoid it [here.](https://ai.google/responsibilities/responsible-ai-practices/)
<br>

```python
model = keras.Sequantial([
	keras.layers.Flatten(input_shape = (28, 28),
	keras.layers.Dense(128, activation=tf.nn.relu),
	keras.layers.Dense(10, activation = tf.nn.softmax)
])
```

`keras.layers.Dense(units=neuron갯수, activation =, input_shape=)` 하나가 layer 하나의 설정 말한다.   
`keras.layers.Flatten`도 레이어 하나를 뜻한다.   
따라서 위는 three layers이다.   
마지막 레이어는 10개 뉴론이다. 왜냐면 10개의 옷 데이터셋이기때문에. 이건 언제나 맞춰줘야한다.   
첫 레이어는 input layer인데 인풋셰입이 28,28 임을 알려주는 option이 들어가있다. 이걸 flatten 1개의 array로 바꿔서 넣어줌.


## Hello World. A Computer Vision Example   
 

```python
import tensorflow as tf
print(tf.__version__)

mnist = tf.keras.datasets.fashion_mnist

(training_images, training_labels), (test_images, test_labels) = mnist.load_data()
```

```python
import matplotlib.pyplot as plt
plt.imghow(training_images[0])
print(training_labels[0])
print(training_images[0])

#normalizing
training_images = training_images/255.0
test_images = test_images/255.0
```

```python
#design the model
model = tf.keras.models.Sequential([tf.keras.layers.Flatten(),
tf.keras.layers.Dense(128, activation=tf.nn.relu),
tf.keras.layers.Dense(10, activation=tf.nn.softmax)])

#complie the model to find the loss function and the optimizer
model.compile(optimizer = tf.train.AdamOptimizer(), loss = 'sparse_categorical_crossentropy')

#fit the model 
model.fit(training_images, trainin_labels, epochs=5)
```
+ `compiling model`: the goal is to make a guess as to what the relationship is btw the input data and the output data   
and measure how well or how badly it did using the loss function, use the `optimizer` to generate a new guess and repeat.   
+ `fitting model`: trying to fit the training images to the training labels.   

그리고 Test data 로 넘어간다. 여기서 loss 값이 더 나쁘게 나오면 문제가 있다. test set에서 덜 정확한 것.   
이때 신경망의 파라메터를 바꾸거나 epochs를 바꾸거나 방법을 시도할 수 있다. [여기서('Beyond Hello World, A Computer Vision Example')](https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C1/W2/ungraded_labs/C1_W2_Lab_1_beyond_hello_world.ipynb) 해당 노트북을 써서 해볼 수 있다.   

>Your job now is to go through the workbook, try the exercises and see by tweaking the parameters on the neural network or changing the epochs   
   
## 






