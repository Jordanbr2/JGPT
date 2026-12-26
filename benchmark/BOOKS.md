# Does more training text improve JGPT?

The starting point is the saved Tiny Shakespeare transformer from [the baseline experiment](README.md). Both checkpoints use the same 65 symbols, 32-character context, single attention head, and 4,384 weights. The Spring Boot application maintains its own separate in-memory model.

## Reproduce

Use Java 21 and the project root. Keep the baseline checkpoint. The first command overwrites only the books checkpoint. The second trains a bigram baseline and evaluates next-letter ranks. The third samples a continuation using the selected weights.

```sh
bash benchmark/books.sh
bash benchmark/books.sh --evaluate
bash benchmark/books.sh "The sun was"
```

Use the six UTF-8 Project Gutenberg downloads under data/books, named by ID. To download a missing file use https://www.gutenberg.org/cache/epub/1342/pg1342.txt for 1342 and substitute the corresponding ID for the others.

| ID | Book |
|---|---|
|1342|Pride and Prejudice|
|1400|Great Expectations|
|1661|The Adventures of Sherlock Holmes|
|2600|War and Peace|
|2701|Moby Dick|
|98|A Tale of Two Cities|

## Method

Strip the Gutenberg envelope, normalize punctuation and accents, and collapse whitespace. Split each book sequentially into 95% training, 2% validation and 3% test. Join evaluation segments with spaces. Shuffle training chunks of up to 20,000 characters using seed 42. Continue training for one pass with a learning rate decaying from 0.0015 toward 0.00015. Select the lowest validation perplexity from the initial model and four checkpoints. Compare test perplexity before and after. The bigram comparison uses the original five Shakespeare passes followed by the same book chunks at its original rate of 0.01.

Test excerpts are from the same books as the training excerpts. This measures prediction of unseen passages within those books. It does not measure instruction following, factual accuracy or ability to converse. The next-letter check excludes nonletter targets and ranks the correct letter against the entire 65-symbol vocabulary.
