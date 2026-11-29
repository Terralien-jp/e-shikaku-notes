---
exam: E資格
concept: トークン化とサブワード
slug: tokenization-subword
tier: B
area: 深層学習
summary: 言語モデルが読む単位は、文字でも単語でもなく、その中間の「サブワード」であることが多いです。BPE・Unigram 言語モデル・WordPiece の作り方の違いと、SentencePiece が何をする道具かをまとめます。
updated: 2026-11-29
sources:
  - title: "Neural Machine Translation of Rare Words with Subword Units"
    url: https://arxiv.org/abs/1508.07909
  - title: "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates"
    url: https://arxiv.org/abs/1804.10959
  - title: "SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing"
    url: https://arxiv.org/abs/1808.06226
  - title: "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation"
    url: https://arxiv.org/abs/1609.08144
  - title: "What do tokens know about their characters and how do they know it?"
    url: https://arxiv.org/abs/2206.02608
  - title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    url: https://arxiv.org/abs/1810.04805
---

## ひとことで言うと

トークン化は、文章をモデルが読む単位（トークン）の列に区切ることです。いまの言語モデルの多くは、単語より細かく文字より粗い**サブワード**を単位にします。よく出る語はひとかたまりのまま、めったに出ない語は小さな部品に分けて表すので、語彙の大きさを抑えたまま、辞書に無い語も部品の組み合わせで表せます。

サブワードの語彙の作り方には、よく隣り合う記号の組を1つずつ合体させていく **BPE**、大きな語彙から不要な部品を削っていく **Unigram 言語モデル**、合体の基準に言語モデルの尤度を使う **WordPiece** があります。**SentencePiece** は、BPE と Unigram を、空白で単語に区切っていない生の文から学習できるようにした道具です。

<div class="analogy">

よく使う言葉ははんこを彫っておき、めったに使わない言葉は一文字ずつのはんこを並べて押す、という仕事のしかたです。はんこの数（語彙）を決めておけば、どんな言葉も押せます。ただし、彫ったはんこの中に何文字あるかは、はんこの面を見ないと分かりません。

</div>

## なぜ必要か

単語を単位にすると、語彙に無い語（未知語）が出たときに表せません。語彙を増やせば埋め込み層と出力層が大きくなり、それでも固有名詞や複合語はいくらでも出てきます。文字を単位にすると未知語は無くなりますが、系列が長くなり、1つの単位が持つ意味が薄くなります。Sennrich ほか（2016）は、翻訳は語彙が開いた問題なのに当時のモデルは固定語彙で動いていたことを出発点に、珍しい語や未知語をサブワード単位の列として符号化する方法を提案しました。

| 単位 | 語彙の大きさ | 未知語 | 系列の長さ |
|---|---|---|---|
| 単語 | 大きい（それでも足りない） | 出る | 短い |
| 文字 | 小さい | 出ない | 長い |
| サブワード | 決めた大きさ（例: 数万） | ほぼ出ない（文字まで分ければ表せる） | 中間 |

## 仕組み

1. **BPE（Byte Pair Encoding）**: 文字の集まりから始めて、学習データの中でいちばん多く隣り合う記号の組を数え、その組を新しい1つの記号に置き換えることをくり返します（Sennrich ほか 2016）。合体の回数で語彙の大きさが決まります。新しい語を区切るときは、学習で覚えた合体の順番どおりに当てはめます
2. **Unigram 言語モデル**: 逆に、十分に大きな候補の語彙から始めます。各サブワードが独立に出るとみなした言語モデルの確率 $p(x)$ を EM アルゴリズムで最適化し、取り除いたときに尤度の下がり方が小さいサブワードを削って、上位の $\eta$%（例えば80%）だけ残すことをくり返します。未知語を防ぐため、1文字のサブワードは必ず残します（Kudo 2018）。1つの文に区切り方の候補が複数あり、それぞれに確率が付くので、学習中に区切り方をくじで変える**サブワード正則化**ができます
3. **WordPiece**: Wu ほか（2016）の翻訳システムで使われた方法です。語彙の大きさ $D$ を決め、学習データの言語モデルの尤度が最大になるように $D$ 個の部品を選びます。単語の先頭には印を付け、例えば "Jet" は "_J" と "et" に分けられます。Wu ほか（2016）は、8k〜32k の語彙で精度と速さのバランスがよかったと報告しています。BERT は 30,000 語の WordPiece 語彙を使いました（Devlin ほか 2019）
4. **SentencePiece**: Kudo と Richardson（2018）による、言語に依存しないトークン化の道具です。前もって単語に区切ってあることを前提にせず、生の文から直接学習します。空白もふつうの記号として扱い、「▁」（U+2581）に置き換えて残すので、区切った列から元の文をそのまま戻せます。中身のアルゴリズムとして BPE と Unigram 言語モデルの両方を持っています

**SentencePiece は BPE や Unigram と並ぶ別のアルゴリズムではなく、それらを動かす道具の名前**だ、というところが取り違えやすい点です。

小さな自作実験で、サブワードで読むと「その語に何文字あるか」が見えにくくなることを確かめました。カタカナ語5,457語を、本物の日本語言語モデル（llm-jp-3）のトークナイザー（Unigram・99,574語）で区切ります。各単位を8次元の埋め込みにして足し合わせ、線形の層で文字数を答える小さなモデルを、1文字ずつ読む版とトークンで読む版の2つ作りました。テストは練習に使っていない1000語です。

| 練習の語数 | 1文字ずつ読む版の正解率 | トークンで読む版の正解率 | テストの語のうち、練習で見ていないトークンを含む割合 |
|---|---|---|---|
| 125 | 92.3〜97.2% | 3.3〜4.8% | 95.6〜97.1% |
| 1000 | 99.9〜100% | 23.7〜26.3% | 64.9〜69.3% |
| 4000 | 99.9〜100% | 61.5〜64.1% | 34.0〜37.1% |

範囲は5回の最小〜最大です。覚える種類は文字なら82種類、トークンなら3,122種類でした。トークンで読む版は、練習で見ていないトークンに何文字入っているかを知らないので、そういう語ではほぼ全部外れます。たとえば「ストロベリー」は1トークンで練習に無く、答えは0文字でした。大きな言語モデルは事情が違い、Kaushal と Mahowald（2022）は、GPT-J や BERT などのトークンの埋め込みから「そのトークンに特定の文字が入っているか」をかなり正確に読み取れることを示しています。それでも、文字を直接は受け取っていないことが、文字数を数える問題で間違えることがある理由の一つです。

## 試験でどう問われるか

このノートの台帳（公式シラバスから作成）では、トークン化は単独の項目になっていません。単語の埋め込み（4.4.i）や、BERT・GPT などの大規模言語モデル（4.4.ii）の入力を問われる場面で、この区別が効きます。

| 問われ方 | 正解に寄る条件 | 引っかけ |
|---|---|---|
| サブワードを使う理由 | 語彙の大きさを抑えつつ、未知語を部品の組み合わせで表せる | 語彙が大きくなるほうが利点だとする |
| BPE の作り方 | 最も多く隣り合う記号の組を合体させていく（小さい語彙から増やす） | 大きな語彙から削っていくとする |
| Unigram 言語モデルの作り方 | 大きな語彙から、尤度への寄与が小さいものを削っていく。区切り方に確率が付く | BPE と同じく合体させていくとする |
| WordPiece | 言語モデルの尤度が最大になるように部品を選ぶ。BERT が使う | 文字単位の語彙だとする |
| SentencePiece | 生の文から学習し、空白も記号として扱う道具。中身は BPE か Unigram | BPE・Unigram と並ぶ第3のアルゴリズムだとする |
| 語彙に無い語 | 小さな部品（最後は文字）に分けて表す | 未知語トークンに置き換えるしかないとする |

## 実装で確かめる

BPE の合体を4回だけ動かします。単語の出現回数は、Sennrich ほか（2016）の図にある例から語末の記号を省いたものです。

```python
from collections import Counter

vocab = {("l", "o", "w"): 5, ("l", "o", "w", "e", "r"): 2,
         ("n", "e", "w", "e", "s", "t"): 6, ("w", "i", "d", "e", "s", "t"): 3}

def most_frequent_pair(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs.most_common(1)[0]       # 同数なら先に数えた組

def merge(vocab, pair):
    out = {}
    for word, freq in vocab.items():
        w, i = [], 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                w.append(word[i] + word[i + 1]); i += 2
            else:
                w.append(word[i]); i += 1
        out[tuple(w)] = freq
    return out

merges = []
for _ in range(4):
    pair, count = most_frequent_pair(vocab)
    merges.append((pair, count))
    vocab = merge(vocab, pair)

print(merges)
# [(('e', 's'), 9), (('es', 't'), 9), (('l', 'o'), 7), (('lo', 'w'), 7)]
print(list(vocab))
# [('low',), ('low', 'e', 'r'), ('n', 'e', 'w', 'est'), ('w', 'i', 'd', 'est')]

assert ("low",) in vocab                 # よく出る語はひとかたまりになる
assert ("low", "e", "r") in vocab        # 珍しい語は部品の組み合わせで表す
```

"newest" と "widest" に共通する "est" が先に1つの記号になり、続いて "low" が1つになります。"lower" は出現回数が少ないので "low" と "e"・"r" の組み合わせのままです。合体の回数を増やすほど、長いかたまりが語彙に入ります。

## 取り違えやすいもの

| 用語 | トークン化との切り分け |
|---|---|
| [単語の埋め込み](/learn/e-shikaku/word-embedding/) | トークンを決めたあとで、各トークンに割り当てるベクトル。どこで区切るかはトークン化の側 |
| [BERT の事前学習](/learn/e-shikaku/bert-pretraining/) | WordPiece で区切った列に対してマスクした語を当てる学習。トークン化そのものは学習しない |
| [パープレキシティ](/learn/e-shikaku/perplexity/) | トークンあたりの値なので、トークン化が違うモデル同士では単純に比べられない |
| 形態素解析 | 辞書と文法で、意味のある最小単位（形態素）に区切る。サブワードは出現の頻度や尤度で区切るので、意味の切れ目と一致するとは限らない |
| [テキストのデータ拡張](/learn/e-shikaku/text-augmentation/) | 文そのものを変える。サブワード正則化は文を変えずに区切り方だけを変える |

## 想起チェック

<details class="recall">
<summary>BPE と Unigram 言語モデルは、語彙を作る向きがどう違うか</summary>

BPE は文字から始めて、よく隣り合う組を合体させて語彙を増やしていきます。Unigram 言語モデルは大きな候補の語彙から始めて、尤度への寄与が小さいものを削って減らしていきます。

</details>

<details class="recall">
<summary>SentencePiece は何をする道具か</summary>

空白で単語に区切っていない生の文から、サブワードの語彙を学習してトークン化する道具です。空白も記号として残すので元の文に戻せます。中身のアルゴリズムは BPE か Unigram 言語モデルです。

</details>

<details class="recall">
<summary>サブワードで読むモデルが、語の文字数を間違えることがあるのはなぜか</summary>

モデルが受け取るのは文字ではなくトークンの番号で、1つのトークンに何文字入っているかは学習から覚えるしかないからです。学習で十分に見ていないトークンでは、その中の文字の数が分かりません。

</details>
