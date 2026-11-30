---
exam: E資格
concept: Nesterov加速
slug: nesterov-acceleration
tier: B
area: 深層学習
summary: モメンタムで先に進んだ位置の勾配を使い、行き過ぎを早めに補正する最適化手法。
updated: 2026-08-22
sources:
  - title: "SGD"
    url: https://docs.pytorch.org/docs/2.13/generated/torch.optim.SGD.html
  - title: "Practical recommendations for gradient-based training of deep architectures"
    url: https://arxiv.org/abs/1206.5533
---

## ひとことで言うと

Nesterov加速は、モメンタムの移動量で少し先へ進んだ位置を仮に作り、その位置で勾配を評価して更新する方法です。現在位置の勾配だけで進む通常のモメンタムより、進み過ぎへの補正が早く入ります。

<div class="analogy">

坂道を下る車が、いまいる場所だけでなく、惰性で進んだ先の路面を見てハンドルを切るイメージです。先の傾きを使うので、曲がり始めの判断が遅れません。

</div>

## なぜ必要か

Nesterov加速では、まず勢いによる予測位置を作り、その予測位置の勾配を次の更新に使います。したがって、モメンタムを捨てずに、先回りした勾配で行き過ぎを抑えます。これは学習率やモメンタム係数を別の最適化手法へ置き換える話ではなく、勾配をどこで評価するかの違いです。

| 手法 | 勾配を取る場所 | 補正のタイミング |
|---|---|---|
| 通常のモメンタム | 現在位置 | 勢いを加えた後 |
| Nesterov加速 | 勢いで進んだ先 | 更新前 |

## 仕組み

$\theta_t$ を時刻 $t$ のパラメータ、$\mathbf{v}_t$ を蓄積する速度、$\eta$ を学習率、$\mu$ をモメンタム係数、$L$ を損失とします。先読み位置 $\widetilde{\theta}_t$ を作り、そこで勾配を取ります。

$$
\widetilde{\theta}_t = \theta_t + \mu\mathbf{v}_t, \qquad
\mathbf{g}_t = \nabla L(\widetilde{\theta}_t)
$$

速度とパラメータを次のように更新します。

$$
\mathbf{v}_{t+1}=\mu\mathbf{v}_t-\eta\mathbf{g}_t, \qquad
\theta_{t+1}=\theta_t+\mathbf{v}_{t+1}
$$

$\mathbf{g}_t$ は先読み位置での損失勾配です。実装では、現在のパラメータを直接書き換えず、一時的な先読み値を作って勾配計算後に元の更新を行います。PyTorchのSGDでは `momentum` が0でないときに `nesterov=True` を指定する形で、この方式を選べます。係数の定義や初回ステップの扱いは実装の更新則を確認してください。

## 試験でどう問われるか

| 問われ方 | 正解に寄る条件 | 引っかけ |
|---|---|---|
| 通常のモメンタムとの差 | 勾配を現在位置ではなく、勢いで進んだ先で評価する | 勢いを使わず毎回先読みするだけとする |
| 更新式の穴埋め | $\widetilde{\theta}_t=\theta_t+\mu\mathbf{v}_t$ を先に作る | $\theta_t-\mu\mathbf{v}_t$ と符号を逆にする |
| 実装設定の確認 | `momentum` を有効にして `nesterov=True` とする | Nesterovだけを単独で有効化できるとする |

## 実装で確かめる

1変数の二次関数で、先読み位置の勾配を使う更新をそのまま実装します。$\theta$ はパラメータ、$L(\theta)=\theta^2/2$ なので勾配は $\theta$ です。

```python
import numpy as np

theta, velocity = 4.0, 0.0
eta, mu = 0.1, 0.9
for _ in range(20):
    lookahead = theta + mu * velocity
    grad = lookahead
    velocity = mu * velocity - eta * grad
    theta += velocity
print(theta)
```

このコードを実行すると `0.4904749238276017` と表示されます。`grad = theta` に変えると、先読みをしない通常のモメンタムとの違いを同じ条件で比較できます。

## 取り違えやすいもの

| 用語 | 勾配を評価する位置 | 見分けるポイント |
|---|---|---|
| [通常のモメンタム](/learn/e-shikaku/momentum-optimization/) | 現在の $\theta_t$ | 現在の勾配に過去の速度を組み合わせる |
| Nesterov加速 | 先読みした $\widetilde{\theta}_t$ | 勢いを加えた仮の位置で勾配を取る |
| [SGD](/learn/e-shikaku/sgd-and-minibatch/) | 現在の $\theta_t$ | 速度の蓄積を使わず、勾配だけで更新する |
| [Adam系](/learn/e-shikaku/adam-family/) | 実装ごとの評価位置 | 一次・二次モーメントを使う別系統の更新則 |

## 想起チェック

<details class="recall">
<summary>Nesterov加速で、通常のモメンタムと最も違う計算箇所はどこか</summary>

勾配を現在位置ではなく、モメンタムによる移動を加えた先読み位置で評価する点です。

</details>

<details class="recall">
<summary>先読み位置を表す式は何か</summary>

$\widetilde{\theta}_t=\theta_t+\mu\mathbf{v}_t$ です。$\theta_t$ はパラメータ、$\mathbf{v}_t$ は速度、$\mu$ はモメンタム係数です。

</details>

<details class="recall">
<summary>PyTorchでNesterovを有効にする前提は何か</summary>

SGDの `momentum` を有効にしたうえで、`nesterov=True` を指定します。

</details>

## 演習

このノートの内容から作った理解確認です。試験の問題文や形式を再現したものではありません。選択肢を1つ決めてから、答えと解説を確かめてください。外れの選択肢にも、そう考えたくなる理由と、どこで外れるかを書いています。

<div class="practice" data-answer="2">

**問1.** ノートの1変数の例（$L(\theta)=\theta^2/2$、$\theta_0=4$、$\mathbf{v}_0=0$、$\eta=0.1$、$\mu=0.9$）で、Nesterov 加速を2ステップ行った後の $\theta$ に最も近い値はどれか。

1. 3.6
2. 2.92
3. 2.88
4. 3.24

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 2。**

1. 1ステップ目の結果です。$\widetilde{\theta}_0=4$、$\mathbf{v}_1=-0.4$、$\theta_1=3.6$ なので、2ステップ目を計算する前の値です。
2. 正解です。2ステップ目は $\widetilde{\theta}_1=3.6+0.9\times(-0.4)=3.24$ で勾配は 3.24。$\mathbf{v}_2=0.9\times(-0.4)-0.1\times3.24=-0.684$ なので、$\theta_2=3.6-0.684=2.916$ です。
3. 勾配を現在位置 $\theta_1=3.6$ で測った通常のモメンタムの値（$\mathbf{v}_2=-0.72$、$\theta_2=2.88$）です。2つは近いので取り違えやすいですが、Nesterov は先読み位置の勾配を使うので 2.916 になります。
4. 2ステップ目の先読み位置 $\widetilde{\theta}_1$ の値です。これは勾配を測る場所であって、更新後のパラメータではありません。

</details>

</div>

<div class="practice" data-answer="4">

**問2.** 1ステップ目（$\mathbf{v}_0=0$）の更新について、Nesterov 加速と通常のモメンタムの関係として最も適切なものはどれか。

1. Nesterov のほうが先を見るので、1ステップ目から更新量が大きく異なる
2. 通常のモメンタムは1ステップ目に勾配を使わないので、更新量が小さくなる
3. 学習率 $\eta$ が同じでも、実装の流儀によって常に逆向きに進む
4. 先読み位置が現在位置と一致するので、2つは同じ更新になる

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 4。**

1. 「先読み」という名前から、初めから違いが出ると考えたくなります。ただし先読み位置は $\widetilde{\theta}_t=\theta_t+\mu\mathbf{v}_t$ で、$\mathbf{v}_0=0$ なら $\theta_0$ そのものです。
2. 速度が 0 なので「勢いが無い＝動かない」と感じるかもしれません。ただし勾配の項はあるので、どちらも $-\eta\mathbf{g}$ だけ動きます。
3. 速度に学習率を含める流儀や符号の取り方が実装で違うと読むと、逆向きになる気がします。ただしそれは書き方の違いで、同じ条件なら進む向きは同じです。
4. 正解です。$\mathbf{v}_0=0$ なので $\widetilde{\theta}_0=\theta_0$ となり、勾配を測る位置も同じです。差が現れるのは速度が溜まった2ステップ目以降です。

</details>

</div>

<div class="practice" data-answer="1">

**問3.** $L(\theta)=\theta^2/2$ の最小点は $\theta=0$。$\theta=0.2$、速度 $\mathbf{v}=-0.4$、$\mu=0.9$ のとき、先読み位置は最小点を行き過ぎている。このとき Nesterov 加速の勾配が通常のモメンタムの勾配と比べてどうなるか、最も適切なものはどれか。

1. 先読み位置の勾配は負になり、速度の減少を弱める向きに働く
2. 先読み位置の勾配は正で、通常の勾配より大きい
3. 先読み位置の勾配は 0 になり、更新が止まる
4. 先読み位置でも勾配の符号は変わらず、補正はまったく入らない

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 1。**

1. 正解です。先読み位置は $0.2+0.9\times(-0.4)=-0.16$ で、勾配は $-0.16$（負）です。$\eta=0.1$ なら $\mathbf{v}'=-0.36-0.1\times(-0.16)=-0.344$ となり、通常の $-0.38$ より負の速度が小さくなります。行き過ぎを早めに補正しています。
2. 勾配は現在位置 0.2 での値 $+0.2$ のように正と思いがちです。ただしNesterov では測る場所が先読み位置の $-0.16$ に変わっており、最小点を越えているので符号が逆です。
3. 最小点を行き過ぎているので「ちょうど 0」と見たくなります。ただし先読み位置は $-0.16$ で、最小点ではありません。
4. 勾配をどこで測っても同じだと考えると、この結論になります。ただし $L$ は位置で勾配が変わる関数で、勾配を測る位置を変えることが Nesterov の違いです。

</details>

</div>
