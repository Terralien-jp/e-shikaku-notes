---
exam: E資格
concept: 多クラス分類損失
slug: multiclass-cross-entropy
tier: B
area: 深層学習
summary: softmax 出力と組み合わせる多クラス分類の損失を、logitsからの安定した計算、勾配、ラベル形式まで実装目線で整理する。
updated: 2026-08-22
sources:
  - title: "CrossEntropyLoss"
    url: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
  - title: "Deep Feedforward Networks"
    url: https://www.deeplearningbook.org/contents/mlp.html
---

## ひとことで言うと

多クラス交差エントロピーは、正解クラスに割り当てた確率が高いほど小さくなる損失です。分類器の最後では、クラスごとの未正規化スコア（logits）を softmax とこの損失へつなぎます。

<div class="analogy">

複数の候補に持ち点を配り、正解の箱に何点残したかを採点する仕組みです。正解箱が空に近いほど、失点は急激に大きくなります。

</div>

## なぜ必要か

多クラス分類では、出力を単なる数値として近づけるより、各クラスの確率分布として正解とのずれを測る方が目的に合います。softmax は logits を確率に変換し、交差エントロピーはその分布のうち正解に対応する成分を評価します。この組み合わせでは、確率化と採点を別々に扱うより勾配が簡潔になります。

| 段階 | 役割 |
|---|---|
| softmax | logitsをクラス確率へ変換 |
| 交差エントロピー | 正解クラスの確率を採点 |

## 仕組み

サンプルの logits を $\mathbf{z}$、クラス $k$ の予測確率を $p_k$、正解を表す one-hot ベクトルを $\mathbf{y}$ とします。クラス数を $K$ とすると、損失は次の形です。

$$
L=-\sum_{k=1}^{K} y_k\log p_k=-\log p_t
$$

$t$ は正解クラスの番号です。one-hot の $y_k$ は正解クラスだけ1なので、実際に残るのは正解クラスの対数確率です。logitsから直接計算する場合は、softmax と対数を個別に計算せず、log-sum-exp の形にまとめます。

$$
L=-z_t+\log\left(\sum_{k=1}^{K}e^{z_k}\right)
$$

softmax は全 logits に同じ定数 $c$ を足しても変わりません。そこで $m=\max_k z_k$ として $z_k-m$ を指数に入れると、確率は変えずに指数のオーバーフローを避けられます。

この組み合わせの要点は、logitsに対する勾配が予測確率と正解 one-hot の差になることです。

$$
\frac{\partial L}{\partial z_k}=p_k-y_k
$$

したがって正解クラスでは予測確率を1へ押し上げ、他クラスでは確率を0へ押し下げる向きになります。実装では「softmaxの出力を作ってから交差エントロピー」ではなく、logitsを損失関数へ渡すAPIを選ぶと、この安定化と勾配計算をまとめて扱えます。

## 試験でどう問われるか

| 問われ方 | 正解に寄る条件 | 引っかけ |
|---|---|---|
| 損失の式 | 正解クラスの確率の負の対数 | 全クラスの確率を同じ重みで足す |
| logitsへの勾配 | $p_k-y_k$ | $y_k-p_k$ と符号を逆にする |
| 数値安定化 | 最大値を引いて指数計算する | 最大値を足す／確率を変えると考える |
| ラベル形式 | 整数 index と one-hot・確率分布でAPIが異なる | one-hotを常に整数ラベルとして渡す |

## 実装で確かめる

NumPyで、maxを引いたsoftmaxと、logitsからの損失・勾配を同じ入力で確認します。

```python
import numpy as np

z = np.array([1.2, -0.3, 0.7])
t = 0
m = z.max()
p = np.exp(z - m) / np.exp(z - m).sum()
loss = -np.log(p[t])
y = np.eye(len(z))[t]
grad = p - y
print(np.round(p.sum(), 6), round(loss, 6), np.round(grad, 6))
```

出力の確率和は `1.0` になり、正解クラスの勾配だけは $p_t-1$、それ以外は各 $p_k$ です。実際のPyTorchでは、整数ラベルなら logits とクラス index を渡し、クラス確率を教師にする場合は確率形式を渡します。softmax済みの値を「logits」として二重に正規化しないことが切り分けの要点です。

## 取り違えやすいもの

| 用語 | 切り分け |
|---|---|
| [softmax](/learn/e-shikaku/softmax-and-onehot/) | logitsをクラス確率へ変換する処理。損失そのものではありません |
| 多クラス交差エントロピー | 正解分布と予測分布を比較する損失。softmaxと組み合わせて使います |
| [平均二乗誤差](/learn/e-shikaku/mse-and-mae/) | 出力の差の二乗を測る損失。確率分類の勾配の形は同じになりません |
| CrossEntropyLoss | PyTorchのAPI。logits入力から交差エントロピーを計算し、整数 indexまたは確率形式のtargetを受けます |

## 想起チェック

<details class="recall">
<summary>softmaxと交差エントロピーを組み合わせたlogitsの勾配は何か</summary>

予測確率 $p_k$ と正解 one-hot $y_k$ の差、$p_k-y_k$ です。

</details>

<details class="recall">
<summary>logitsから指数を計算する前に最大値を引く理由は何か</summary>

全成分への平行移動ではsoftmaxの値が変わらないため、最大値を引いて指数のオーバーフローを抑えます。

</details>

<details class="recall">
<summary>PyTorchで整数ラベルとone-hotに違いはあるか</summary>

あります。クラス indexを渡す形式と、クラス確率を渡す形式を使い分けます。ラベルの配列形式を確認してからAPIを選びます。

</details>

## 演習

このノートの内容から作った理解確認です。試験の問題文や形式を再現したものではありません。選択肢を1つ決めてから、答えと解説を確かめてください。外れの選択肢にも、そう考えたくなる理由と、どこで外れるかを書いています。

<div class="practice" data-answer="2">

**問1.** 3クラス分類で logits が $\mathbf z=(1.2,-0.3,0.7)$、正解は2番目のクラスである。softmax の確率は約 $(0.547,\,0.122,\,0.331)$ になる。損失（自然対数）に最も近い値はどれか。

1. 約 0.12
2. 約 2.10
3. 約 0.60
4. 約 1.10

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 2。**

1. 0.12 は正解クラスの確率 $p_t$ そのものです。損失はその負の対数 $-\log p_t$ なので、確率が小さいほど大きくなります。
2. 正解です。損失は $-\log p_t=-\log0.122\approx2.10$ です。正解クラスの確率が低いので大きな値になります。
3. 0.60 は、確率が最大の1番目のクラスを正解として計算した値です。損失に使うのは予測の最大値ではなく、正解クラスの確率です。
4. 1.10 は $\log3$ で、3クラスに一様に確率を配ったときの値です。ここでは正解クラスに一様より低い確率しか置いていないので、それより大きくなります。

</details>

</div>

<div class="practice" data-answer="3">

**問2.** 3クラス分類で、あるサンプルの予測確率が $\mathbf p=(0.2,\,0.5,\,0.3)$、正解は2番目のクラスである。logits に対する勾配 $\partial L/\partial z_k$ として正しいものはどれか。

1. $(-0.2,\,0.5,\,-0.3)$
2. $(0.2,\,0.5,\,0.3)$
3. $(0.2,\,-0.5,\,0.3)$
4. $(0,\,-0.5,\,0)$

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 3。**

1. 符号がすべて逆です。$y_k-p_k$ と書き間違えると、この向きになります。勾配降下で動かす向きは $-\partial L/\partial z_k$ なので、正解クラスの logit が下がってしまいます。
2. one-hot を引き忘れた形です。勾配は $p_k-y_k$ なので、正解クラスだけは $p_t-1$ になります。
3. 正解です。$p_k-y_k$ なので、正解クラスは $0.5-1=-0.5$、ほかは確率そのものです。正解の logit を押し上げ、ほかを押し下げる向きです。
4. 正解クラスだけが更新されると考えたくなります。ただし softmax は全 logits で正規化されるので、ほかのクラスにも確率に比例した勾配が残ります。

</details>

</div>

<div class="practice" data-answer="1">

**問3.** モデルの最後に softmax を入れて確率を出し、その出力を logits として `CrossEntropyLoss` に渡した。3クラスで、モデルが正解クラスに確率 1.0、ほかに 0 を出す最良の場合、損失の最小値はおよそいくつか。

1. 約 0.55
2. 0
3. 約 1.10
4. 無限大

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 1。**

1. 正解です。損失の内部でもう一度 softmax がかかります。入力は $(1,0,0)$ なので正解クラスの確率は $e/(e+2)\approx0.576$ にしかならず、損失は約 0.55 で下げ止まります。
2. 確率 1.0 を出せば $-\log1=0$ になると考えたくなります。ただし損失の内部で再び正規化されるので、入力が $(1,0,0)$ のままでは確率は 1 になりません。
3. 1.10 は $\log3$、つまり3クラスが一様なときの値です。入力に差があるので、一様よりは小さくなります。
4. 確率 0 のクラスを対数に入れると発散しそうに見えます。ただし損失に入るのは正解クラスの確率だけで、しかも再正規化後は 0 にならないので、無限大にはなりません。

</details>

</div>
