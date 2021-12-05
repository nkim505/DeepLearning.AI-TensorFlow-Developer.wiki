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
6. When exploring the graphs, the loss levelled out at about .75 after 2 epochs, but the accuracy climbed close to 1.0 after 15 epochs. What's the significance of this?   
There was no point training after 2 epochs, as we overfit to the training data
7. Why is the validation accuracy a better indicator of model performance than training accuracy?   
The validation accuracy is based on images that the model hasn't been trained with, and thus a better indicator of how the model will perform with new images.
8. Why is overfitting more likely to occur on smaller datasets?   
Because there's less likelihood of all possible features being encountered in the training process.

