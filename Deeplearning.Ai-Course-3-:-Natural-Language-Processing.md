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
import json # allows you to load data in JSON format and automatically create a Python data structure from it.

with open("./sarcasm.json", 'r') as f:
    datastore = json.load(f)

sentences = [] 
labels = []
urls = []
for item in datastore:
    sentences.append(item['headline'])
    labels.append(item['is_sarcastic'])
    urls.append(item['article_link'])
```
