# Week 1.
## Lectures
### Using APIs for NLP

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer

sentences = [
    'I love my dog',
    'I love my cat',
    'You love my dog!'
]

tokenizer = Tokenizer(num_words = 100)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index
print(word_index)

#결과: {'i':3, ....., 'dog':4}
```

### Lab 1. tokenize_basic
>  how to tokenize the words and sentences, building up a dictionary of all the words to make a corpus(말뭉치)
* link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C3/W1/ungraded_labs/C3_W1_Lab_1_tokenize_basic.ipynb

* `sequences=tokenizer.texts_to_sequences(sentences)` 하면, 문장이 encoding된 모양으로 나온다. [1,2,4,5] 이렇게.
근데 이제 fit_on_texts()에서 indexing하지 않은 단어는 안나오게 된다.
* 이로써 알 수 있는 것.
1. 많은 단어량을 확보하기 위해서 아주 큰 training data 가 필요하다.
2. 보지 못한 단어가 나온다면 그냥 무시하는 것이 아니라 어떤 특정 값을 매겨주는 것이 좋아보인다.

### Lab 2. sequences_basic
* Link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C3/W1/ungraded_labs/C3_W1_Lab_2_sequences_basic.ipynb

```python
import tensorflow as tf
from tensorflow import keras


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences #길이가 다른 문장들을 이용할 때, 
# 다 같은 길이의 문장이 되도록 짧은 것은 padding하거나 긴 것은 truncate 해주는 기능.


sentences = [
    'I love my dog',
    'I love my cat',
    'You love my dog!',
    'Do you think my dog is amazing?'
]

tokenizer = Tokenizer(num_words = 100, oov_token="<OOV>") # oov_token: word index에서 인식 안되는 단어를 위해 special token도 만들겠다
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index

# 그리고 이제 문장 내의 단어들을 sequences of tokens으로 전환하기 by calling 'texts_to_sequences()' method
sequences = tokenizer.texts_to_sequences(sentences)

padded = pad_sequences(sequences, maxlen=5) # max length를 5 words로, 그러면 4 words 문장은 pre-padded되어 0 * * * * 됨.
# 6 words 문장은 앞에 한 단어가 erase 된다.
print("\nWord Index = " , word_index)
print("\nSequences = " , sequences)
print("\nPadded Sequences:")
print(padded)


# Try with words that the tokenizer wasn't fit to
test_data = [
    'i really love my dog',
    'my dog loves my manatee'
]

test_seq = tokenizer.texts_to_sequences(test_data)
print("\nTest Sequence = ", test_seq)

padded = pad_sequences(test_seq, maxlen=10)
print("\nPadded Test Sequence: ")
print(padded)

```

### Sarcasm, really?

```python
#json 파일을 파이썬 구조로 만드는 라이브러리
import json # allows you to load data in JSON format and automatically create a Python data structure from it.

with open("/sarcasm.json", 'r') as f:
    datastore = json.load(f)

sentences = [] 
labels = []
urls = []
for item in datastore:
    sentences.append(item['headline'])
    labels.append(item['is_sarcastic'])
    urls.append(item['article_link'])
```
### lab 3. sarcasm
* link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C3/W1/ungraded_labs/C3_W1_Lab_3_sarcasm.ipynb

```python
word_index = tokenizer.word_index
print(len(word_index)) #인덱스가 몇 개나 만들어졌는지
print(word_index) # order of commonality로 숫자가 매겨진다.
sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, padding='post')
print(padded[0])
print(padded.shape) #26709 sentences in the dataset and they are 40 characters long
```
## Quiz

1. What is the name of the object used to tokenize sentences?
-> Tokenizer

1. What is the name of the method used to tokenize a list of sentences?
-> fit_on_texts(sentences)

1. Once you have the corpus tokenized, what’s the method used to encode a list of sentences to use those tokens?
-> texts_to_sequences(sentences)

1. When initializing the tokenizer, how to you specify a token to use for unknown words?
-> oov_token=<Token>

1. If you don’t use a token for out of vocabulary words, what happens at encoding?
-> The word isn’t encoded, and is skipped in the sequence

1. If you have a number of sequences of different lengths, how do you ensure that they are understood when fed into a neural network?
-> Make sure that they are all the same length using the pad_sequences method of the tokenizer

1. If you have a number of sequences of different length, and call pad_sequences on them, what’s the default result?
-> They’ll get padded to the length of the longest sequence by adding zeros to the beginning of shorter ones

1. When padding sequences, if you want the padding to be at the end of the sequence, how do you do it?
-> Pass padding=’post’ to pad_sequences when initializing it

## Optional Assignment- Explore the BBC news archive (해보기)
> For this exercise you’ll get the BBC text archive. Your job will be to tokenize the dataset, removing common stopwords. A great source of these stop words can be found here.
* [BBC text archive](http://mlg.ucd.ie/datasets/bbc.html)
* [A great source of these stop words](https://github.com/Yoast/YoastSEO.js/blob/develop/src/config/stopwords.js)
* [Solution](https://colab.research.google.com/github/https-deeplearning-ai/tensorflow-1-public/blob/adding_C3/C3/W1/assignment/C3_W1_Assignment_Solution.ipynb)

# Week 2.
> you'll take that to the next step using something called **Embeddings**, that takes these numbers and starts to establish sentiment(정서, 감정) from them, so that you can begin to classify and then later predict texts.
## Lectures
### IMBD review dataset
> You will find here 50,000 movie reviews which are classified as positive of negative. 
* http://ai.stanford.edu/~amaas/data/sentiment/

### Lab1. 
* link: https://github.com/https-deeplearning-ai/tensorflow-1-public/blob/main/C3/W2/ungraded_labs/C3_W2_Lab_1_imdb.ipynb

```python
!pip install tensorflow==2.5.0

import tensorflow as tf
print(tf.__version__)

#!pip install -q tensorflow-datasets

import tensorflow_datasets as tfds
imdb, info = tfds.load("imdb_reviews", with_info=True, as_supervised=True) #imdb_reviews가져오기

import numpy as np

train_data, test_data = imdb['train'], imdb['test'] # 각각 나눠줬음

training_sentences = []
training_labels = []

testing_sentences = []
testing_labels = []

# str(s.tonumpy()) is needed in Python3 instead of just s.numpy()
for s,l in train_data:
  training_sentences.append(s.numpy().decode('utf8'))
  training_labels.append(l.numpy())
  
for s,l in test_data:
  testing_sentences.append(s.numpy().decode('utf8'))
  testing_labels.append(l.numpy())
  
training_labels_final = np.array(training_labels)
testing_labels_final = np.array(testing_labels)

vocab_size = 10000
embedding_dim = 16
max_length = 120
trunc_type='post'
oov_tok = "<OOV>"


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words = vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
sequences = tokenizer.texts_to_sequences(training_sentences)
padded = pad_sequences(sequences,maxlen=max_length, truncating=trunc_type)

testing_sequences = tokenizer.texts_to_sequences(testing_sentences)
testing_padded = pad_sequences(testing_sequences,maxlen=max_length)

reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])

def decode_review(text):
    return ' '.join([reverse_word_index.get(i, '?') for i in text])

print(decode_review(padded[3]))
print(training_sentences[3])

### How can we use vectors?
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, embedding_dim, input_length=max_length),
    tf.keras.layers.Flatten(),
    #tf.keras.layers.GlobalAveragePooling1D(), #도 flatten 대신 사용 가능하다. output shape = 16 (simple하고 조금 더 빠름)
    tf.keras.layers.Dense(6, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()


### More into the details
num_epochs = 10
model.fit(padded,
    training_labels_final, 
    epochs=num_epochs,
    validation_data=(testing_padded, testing_labels_final))

e = model.layers[0]
weights = e.get_weights()[0]
print(weights.shape) # shape: (vocab_size, embedding_dim)

#write the vector and metadata auto files.
import io

out_v = io.open('vecs.tsv', 'w', encoding='utf-8')
out_m = io.open('meta.tsv', 'w', encoding='utf-8')
for word_num in range(1, vocab_size):
  word = reverse_word_index[word_num]
  embeddings = weights[word_num]
  out_m.write(word + "\n")
  out_v.write('\t'.join([str(x) for x in embeddings]) + "\n")
out_v.close()

try:
  from google.colab import files
except ImportError:
  pass
else:
  files.download('vecs.tsv')
  files.download('meta.tsv')

# and go to the tensorflow rending projector on projector.tensorflow.org

out_m.close()

```

