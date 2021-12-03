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


### Hello World. A Computer Vision Example   
 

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
   

### Using callbacks to control training
> Q. How can I stop training when I reach a point that I want to be at? What do I always have to hard code it to go for a certain number of epochs?    A. The training loop does support callbacks

모든 epoch마다 우리는 코드 함수를 callback 할 수 있다.

```python
model.fit(training_images, training_labels, epochs = 5
```
여기서 model.fit 함수는 트레이닝 루프를 실행한다.

그리고 callback 코드를 파이썬으로 작성하면 아래와 같다.

```python
class myCallback(tf.keras.callbacks.Callback):
def on_epoch_end(self,epoch, logs={}):
if(logs.get('loss')<0.4:
print("\n Loss is low so cancelling training!")
self.model.stop_training = True
```

이제 우리가 만든 myCallback 클래스를 가지고 원래 만들어놨던 코드를 수정하면 이렇게 된다.

```python
callbacks = myCallback()
mnist = tf.keras.datasets.fashion_mnist
(training_images, traning_labels), (test_images, test_labels) = mnist.load_data()
training_images = training_images/255.0
test_images = test_images / 255.0
model = tf.keras.models.Sequential([
tf.keras.layers.Flatten(input_shape - (28,28)),
tf.keras.layers.Dense(512, activation = tf.nn.relu),
tf.keras.layers.Dense(10, activation = tf.nn.softmax)
])
model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy')
model.fit(training_images, training_labels, epochs = 5)
```
<br>
시작점에서 `callback = myCallback()` 넣어주고, 마지막에 model.fit 안에서 파라메터로 `callbacks = [callbacks]`을 넣어준다.
<br>
<br>
> See how to implement Callbacks (Lab 2)   Experiment with using Callbacks in [this notebook](https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C1/W2/ungraded_labs/C1_W2_Lab_2_callbacks.ipynb) -- work through it to see how they perform!
<br>
```python
class myCallback(tf.keras.callbacks.Callback):
  def on_epoch_end(self, epoch, logs={}):
    if(logs.get('accuracy')>0.6):
      print("\nReached 60% accuracy so cancelling training!")
      self.model.stop_training = True

mnist = tf.keras.datasets.fashion_mnist

(x_train, y_train),(x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

callbacks = myCallback()

model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(512, activation=tf.nn.relu),
  tf.keras.layers.Dense(10, activation=tf.nn.softmax)
])
model.compile(optimizer=tf.optimizers.Adam(),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=10, callbacks=[callbacks])
```
<br>
<br>

**exercise tip** : nomalization하니까 5번째 epoch에서 acc>0.99 성공함.
nomalization 안했을 때는 10번째에서도 0.95 정도였음.




# Course 1. Week 3.
##Enhancing Vision with Convolutional Neural Networks
### What are convolutions and pooling?

>  there's a lot of wasted space in each image. While there are only 784 pixels, it will be interesting to see if there was a way that we could condense the image down to the important features that distinguish what makes it a shoe, or a handbag, or a shirt. That's where convolutions come in

convolution과 pooling은 이미 Andrew 강의에서 공부했으므로 자세한 노트하지 않음.
Convolution과 pooling을 함께 쓰면 매우 powerful해진다.


> * [Conv2D 설명사이트](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D)   * [MaxPooling2D 설명 사이트](https://www.tensorflow.org/api_docs/python/tf/keras/layers/MaxPool2D) 

### Implementing Convolutional layers (코딩으로 구현하기)

```puthon
model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(512, activation=tf.nn.relu),
  tf.keras.layers.Dense(10, activation=tf.nn.softmax)
])
```

