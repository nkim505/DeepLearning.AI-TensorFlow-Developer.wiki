# Course 2. Week 1.
## Lectures
### Looking at the notebook (Lab 1)
[Link](https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C2/W1/ungraded_lab/C2_W1_Lab_1_cats_vs_dogs.ipynb)

### Looking at accuracy and loss
```python
history = model.fit_generator(
...
verbose = 2)

acc = history.history['acc']
val_acc = history.history['val_acc']

epochs = range(len(acc))

plt.plot(epochs, acc)
plt.plot(epochs, val_acc)
plt.title('Training and Validation accuracy')

plt.figure()

plt.plot(epochs, loss)
plt.plot(epochs, val_loss)
plt.title('Training and Validation loss')
```
> 마지막 비디오의 끝에서 훈련 히스토리를 탐색하는 방법을 보았고 흥미로운 현상을 발견했습니다. 훈련 데이터 세트의 정확도가 매우 높았지만 몇 에포크 후에 검증 세트가 평준화되는 것을 보았습니다. 이것은 우리가 다시 과대적합되었다는 분명한 신호입니다. 더 많은 데이터를 사용하면 이에 도움이 되지만 더 작은 데이터 세트에도 사용할 수 있는 몇 가지 다른 기술이 있습니다. 그리고 우리는 다음 주 수업에서 그들을 볼 것입니다!

## Quiz
1. What does flow_from_directory give you on the ImageGenerator?   
The ability to easily load images for training   
The ability to pick the size of training images   
The ability to automatically label images based on their directory name   
All of the above   
2. If my Image is sized 150x150, and I pass a 3x3 Convolution over it, what size is the resulting image?   
148*148
3. If my data is sized 150x150, and I use Pooling of size 2x2, what size will the resulting image be?   
75x75
4. If I want to view the history of my training, how can I access it?   
Create a variable ‘history’ and assign it to the return of model.fit or model.fit_generator   
5. What’s the name of the API that allows you to inspect the impact of convolutions on the images?    
The model.layers API
6. When exploring the graphs, the loss leveled out at about .75 after 2 epochs, but the accuracy climbed close to 1.0 after 15 epochs. What's the significance of this?   
There was no point training after 2 epochs, as we overfit to the training data
7. Why is the validation accuracy a better indicator of model performance than training accuracy?   
The validation accuracy is based on images that the model hasn't been trained with, and thus a better indicator of how the model will perform with new images.
8. Why is overfitting more likely to occur on smaller datasets?   
Because there's less likelihood of all possible features being encountered in the training process.

# Course 2. Week 2.
## Lectures
* https://github.com/keras-team/keras-preprocessing
* Image data preprocessing function들 설명 사이트: https://keras.io/api/preprocessing/image/
### Coding augmentation with ImageDataGenerator

```python
train_datagen = ImageDataGenerator(rescale=1./255,
      rotation_range=40, #랜덤으로 로테이트
      width_shift_range=0.2,
      height_shift_range=0.2,
      shear_range=0.2,
      zoom_range=0.2, #줌인 비율
      horizontal_flip=True, #가로로 뒤집기
      fill_mode='nearest') 
train_generator = train_datagen.flow_from_directory(TRAINING_DIR,
                                                    batch_size=100,
                                                    class_mode='binary',
                                                    target_size=(150, 150))

validation_datagen = ImageDataGenerator(rescale=1./255,
      rotation_range=40,
      width_shift_range=0.2,
      height_shift_range=0.2,
      shear_range=0.2,
      zoom_range=0.2,
      horizontal_flip=True,
      fill_mode='nearest')
validation_generator = validation_datagen.flow_from_directory(VALIDATION_DIR,
                                                              batch_size=100,
                                                              class_mode='binary',
                                                              target_size=(150, 150))

```
### Lab 1: cats_v_dogs_augmentation
link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C2/W2/ungraded_labs/C2_W2_Lab_1_cats_v_dogs_augmentation.ipynb

### Demonstrating overfitting in cats vs. dogs
> Meanwhile, the validation topped out at around 70 percent, and that's overfitting clearly been demonstrated. In other words, the neural network was terrific at finding a correlation between the images and labels of cats versus dogs for the 2,000 images that it was trained on, but once it tried to predict the images that it previously hadn't seen, it was about 70 percent accurate. It's a little bit like the example of the shoes we spoke about earlier. 

### The impact of augmentation on Cats vs. Dogs
> Now that we’ve seen it overfitting, let’s next look at how, with a simple code modification, we can add Augmentation to the same Convolutional Neural Network to see how it gives us better training data that overfits less!
이런 트레이닝데이터의 오버피팅 문제를 이미지 augmentation으로 어느 정도 완화 가능하다.

### Adding augmentation to cats vs. dogs
augmentation으로 트레이닝데이터의 acc이 조금 떨어졌지만 vali set의 결과는 전보다 나아져서 오버피팅의 문제를 어느정도 해소했다는 사인을 볼 수 있다.

### Lab2 :horses_v_humans_augmentation
link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C2/W2/ungraded_labs/C2_W2_Lab_2_horses_v_humans_augmentation.ipynb

### Exploring augmentation with horses vs. humans
> So by the time the training has completed, we can see the same pattern. The training accuracy is trending towards 100 percent, but the validation is fluctuating in the 60s and 70s. Let's plot this, we can see that the training accuracy climbs steadily in the way that we would want, but the validation fluctuated like crazy. So what we can learn from this is that the image augmentation introduces a random element to the training images but if the validation set doesn't have the same randomness, then its results can fluctuate like this. **So bear in mind that you don't just need a broad set of images for training, you also need them for testing or the image augmentation won't help you very much.**

training 에 augmentation줄 때 test에도 동일하게 해줘야 효력이 있다.

## Quiz
3. When training with augmentation, you noticed that the training is a little slower. Why?   
Because the image processing takes cycles
4. What does the fill_mode parameter do?   
It attempts to recreate lost information after a transformation like a shear
6. How does Image Augmentation help solve overfitting?   
It manipulates the training set to generate more scenarios for features in the images
8. Using Image Augmentation effectively simulates having a larger data set for training.   
True   




# Course 1. Week 3.
## Lectures
> you'll learn how to implement transfer learning and use it to get your models to not only train faster but also get higher accuracy. 

###  

