---
exam: E資格
concept: VAE
slug: vae
tier: A
area: 深層学習
summary: 入力から潜在変数の分布を推定するエンコーダと、潜在変数からデータを生成するデコーダを組み合わせ、変分下限を再パラメータ化して学習する生成モデルです。
updated: 2026-08-22
sources:
  - title: "Auto-Encoding Variational Bayes"
    url: https://arxiv.org/abs/1312.6114
---

## ひとことで言うと

VAE（Variational Auto-Encoder）は、入力データを1個のコードに圧縮するのではなく、潜在変数 $\mathbf{z}$ の分布を推定してからデータを生成するモデルです。エンコーダは入力 $\mathbf{x}$ から近似事後分布 $q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ を出力し、デコーダはそのサンプルを使って生成分布 $p_{\boldsymbol{\theta}}(\mathbf{x}|\mathbf{z})$ を表します。$\boldsymbol{\phi}$ はエンコーダ、$\boldsymbol{\theta}$ は生成モデルのパラメータです。

<div class="analogy">

写真を「1枚の代表ラベル」に置き換えるのではなく、「この写真はこの範囲の特徴を持つ」という封筒に入れて渡す仕組みです。デコーダは封筒から1点を取り出して、元らしい写真を生成します。封筒の広がりを無視しないため、潜在空間からのサンプリングが学習の中心になります。

</div>

## なぜ必要か

通常のオートエンコーダは、入力をエンコーダで潜在表現に写し、デコーダで復元します。しかし、決定論的な1点の表現だけでは、潜在空間の途中の点を選んで妥当なデータを生成できるとは限りません。復元誤差だけを小さくすることと、生成モデルとして潜在変数を扱えることは同じではありません。

VAEでは、生成側の事後分布 $p_{\boldsymbol{\theta}}(\mathbf{z}|\mathbf{x})$ を直接求める代わりに、エンコーダが $q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ を近似します。原論文の狙いは、連続潜在変数を持ち、真の事後分布が扱いにくいモデルでも、認識モデルをデータごとに最適化する高価な反復推論なしに学習しやすくすることです。

| モデル | 潜在表現 | 学習の見方 |
|---|---|---|
| 通常のオートエンコーダ | 1点のコード | 復元誤差を小さくする |
| VAE | 条件付き分布 $q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ | 復元と事前分布への整合を同時に扱う |

## 仕組み

まず、入力 $\mathbf{x}$ と潜在変数 $\mathbf{z}$ の生成モデルを考えます。データ1点に対する対数周辺尤度 $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ は、近似事後分布を導入すると次のように分解できます。

$$
\log p_{\boldsymbol{\theta}}(\mathbf{x}) = \mathcal{L}(\boldsymbol{\theta},\boldsymbol{\phi};\mathbf{x}) + D_{KL}\left(q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})\,\|\,p_{\boldsymbol{\theta}}(\mathbf{z}|\mathbf{x})\right)
$$

KLダイバージェンスは0以上なので、$\mathcal{L}$ は対数周辺尤度の下限です。実際に最大化するELBOは、生成モデルの事前分布 $p_{\boldsymbol{\theta}}(\mathbf{z})$ を使って次の2項に書けます。

$$
\mathcal{L}(\boldsymbol{\theta},\boldsymbol{\phi};\mathbf{x}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})}\left[\log p_{\boldsymbol{\theta}}(\mathbf{x}|\mathbf{z})\right] - D_{KL}\left(q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})\,\|\,p_{\boldsymbol{\theta}}(\mathbf{z})\right)
$$

第1項の期待対数尤度は再構成項です。サンプルした $\mathbf{z}$ からデコーダが元の $\mathbf{x}$ を高い確率で出せるようにするので、データへの適合を担います。第2項のKL項は、入力ごとの近似事後分布を事前分布から離れすぎないようにする正則化です。したがって損失として実装すると、再構成損失にKLダイバージェンスを加えた形になります。KL項を単なる飾りのペナルティと見ると、生成時に潜在空間からサンプルできる理由を取り逃がします。

ガウス事前分布と対角共分散のガウス近似事後分布を使う場合、エンコーダは平均 $\boldsymbol{\mu}(\mathbf{x})$ と標準偏差 $\boldsymbol{\sigma}(\mathbf{x})$ を出力します。サンプリングをそのまま書くと勾配計算の経路が確率変数で切れます。そこで、標準正規乱数 $\boldsymbol{\epsilon}$ を外から与え、次の決定論的な変換にします。

$$
\mathbf{z} = \boldsymbol{\mu}(\mathbf{x}) + \boldsymbol{\sigma}(\mathbf{x}) \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0},\mathbf{I})
$$

$\odot$ は要素ごとの積、$\mathbf{0}$ は零ベクトル、$\mathbf{I}$ は単位行列です。乱数そのものではなく $\boldsymbol{\mu}$ と $\boldsymbol{\sigma}$ を通る計算として $\mathbf{z}$ を表すため、デコーダの再構成項からエンコーダまで連鎖律で勾配を流せます。これが再パラメータ化トリックです。乱数を消したのではなく、勾配を追える形に乱数の位置を移した、と捉えると実装上の意図が明確です。

## 試験でどう問われるか

| 問われ方 | 正解に寄る条件 | 引っかけ |
|---|---|---|
| ELBOの2項の意味 | 再構成項はデータへの適合、KL項は近似事後と事前分布の距離 | KL項を再構成誤差の一部とする |
| エンコーダの出力 | 潜在変数の分布のパラメータ（平均・分散など） | 決定論的な潜在ベクトル1個だけを出す |
| 再パラメータ化の目的 | サンプリングを $\boldsymbol{\mu},\boldsymbol{\sigma}$ と外生乱数の変換にし、勾配を流す | サンプル数を増やすための技巧とする |
| ELBOを最大化する理由 | 対数周辺尤度の下限であり、KL項が非負 | ELBOが対数尤度そのものだとする |
| 生成時の潜在変数 | 事前分布から $\mathbf{z}$ をサンプルしてデコーダへ渡す | 学習時の入力ごとの $\mathbf{x}$ を必ず必要とする |

## 実装で確かめる

次の最小例では、標準正規分布から乱数を取り出し、エンコーダの平均と標準偏差を通して $\mathbf{z}$ を作ります。対角ガウス同士のKL項も同じサンプルについて計算します。再構成項は、デコーダが返す対数尤度として別に評価する設計です。

```python
import numpy as np

rng = np.random.default_rng(7)
mu = np.array([0.4, -0.2])
log_var = np.array([-0.3, 0.5])
sigma = np.exp(0.5 * log_var)
epsilon = rng.normal(size=mu.shape)
z = mu + sigma * epsilon

# q(z|x)=N(mu, diag(exp(log_var))) と N(0, I) のKL
kl = 0.5 * np.sum(np.exp(log_var) + mu**2 - 1.0 - log_var)
print("z:", z)
print("kl:", kl)
```

ここで乱数を固定しても、$\mathbf{z}$ は $\boldsymbol{\mu}$ と $\boldsymbol{\sigma}$ の関数として計算されています。実際の学習では、デコーダが出した分布の対数尤度を再構成項にし、\`kl\` を足した負のELBOを最小化します。対角ガウスの場合、KL項はサンプリングせず解析的に計算できるため、乱数推定のノイズをこの項に持ち込みません。

## 取り違えやすいもの

| 用語 | VAEとの切り分け |
|---|---|
| [通常のオートエンコーダ](/learn/e-shikaku/autoencoder/) | 復元する1点のコードが中心。VAEはコードを条件付き分布として扱い、KL項を含む下限を最適化する |
| 変分推論 | 近似事後を最適化する枠組み。VAEはその認識モデルにニューラルネットを使う構成 |
| 再構成誤差 | ELBOの再構成項に対応するが、VAEの目的関数全体ではない |
| [GAN](/learn/e-shikaku/gan/) | 生成器と識別器の競合で学習するモデルで、VAEのELBOや再パラメータ化とは別の仕組み |
| [拡散モデル](/learn/e-shikaku/diffusion-model/) | ノイズ除去過程を学習する生成モデルで、VAEの潜在分布と同じものではない |

## 想起チェック

<details class="recall">
<summary>ELBOを構成する2項は、それぞれ何を押し上げ、何を抑えるか</summary>

再構成項は、潜在変数から元データを説明する対数尤度を押し上げます。KL項は、入力ごとの近似事後分布が事前分布から離れすぎることを抑えます。

</details>

<details class="recall">
<summary>VAEのエンコーダは、通常のオートエンコーダと違って何を出力するか</summary>

潜在変数 $\mathbf{z}$ の近似事後分布を定めるパラメータです。対角ガウスなら平均 $\boldsymbol{\mu}(\mathbf{x})$ と標準偏差または対数分散を出力します。

</details>

<details class="recall">
<summary>再パラメータ化トリックは、なぜサンプリングを置き換えるのか</summary>

乱数を $\boldsymbol{\mu}(\mathbf{x})+\boldsymbol{\sigma}(\mathbf{x})\odot\boldsymbol{\epsilon}$ の外生入力に分離し、再構成項からエンコーダのパラメータまで勾配を流せるようにするためです。

</details>

<details class="recall">
<summary>ELBOを最大化することと、対数周辺尤度を最大化することの関係は</summary>

ELBOは対数周辺尤度の下限です。両者の差は近似事後分布と真の事後分布のKLダイバージェンスで、0以上になります。

</details>

## 演習

このノートの内容から作った理解確認です。試験の問題文や形式を再現したものではありません。選択肢を1つ決めてから、答えと解説を確かめてください。外れの選択肢にも、そう考えたくなる理由と、どこで外れるかを書いています。

<div class="practice" data-answer="2">

**問1.** 実装で、$\mathbf{z}$ を $\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$ の形で作らず、$q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ からのサンプル結果を、勾配を追えない定数として扱ってしまった。対角ガウスで KL 項を解析的に計算しているとき、エンコーダへの勾配として最も適切なものはどれか。

1. 再構成項も KL 項も勾配が届かず、エンコーダはまったく更新されない
2. KL 項の勾配は $\boldsymbol{\mu},\boldsymbol{\sigma}$ から直接届くが、再構成項の勾配は $\mathbf{z}$ のところで途切れる
3. 乱数が入る分だけ勾配のばらつきが増えるが、両方の項の勾配はエンコーダに届く
4. デコーダへの勾配も計算できなくなり、学習全体が止まる

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 2。**

1. 「サンプリングで勾配が切れる」と覚えていると、すべてが止まるように思えます。ただし KL 項は $\boldsymbol{\mu},\boldsymbol{\sigma}$ の式から解析的に計算でき、サンプルを経由しません。切れるのは $\mathbf{z}$ を通る再構成項の経路だけです。
2. 正解です。再構成項の勾配はデコーダから $\mathbf{z}$ を通ってエンコーダへ戻る必要があります。$\mathbf{z}$ が定数のままだと、この連鎖律の経路が途切れます。再パラメータ化は、この経路を $\boldsymbol{\mu},\boldsymbol{\sigma}$ に通す変換です。
3. 再パラメータ化は「ばらつきを減らす技巧」と説明されることがあるので、乱数の問題に見えます。しかし問題は分散の大きさではなく、勾配が届く経路があるかどうかです。
4. デコーダの入力として $\mathbf{z}$ が渡されるので、デコーダ側の勾配は普通に計算できます。途切れるのはデコーダより手前、エンコーダへ戻る側です。

</details>

</div>

<div class="practice" data-answer="4">

**問2.** KL 項を取り除き、再構成誤差だけで VAE を学習した。生成時に事前分布 $\mathcal{N}(\mathbf{0},\mathbf{I})$ から $\mathbf{z}$ をサンプルしてデコーダへ渡すとき、最も起きやすいことはどれか。

1. 再構成がより正確になるので、事前分布からのサンプルでも生成品質が上がる
2. 損失の形が変わるだけで、事前分布からのサンプルが妥当な出力になるかどうかには影響しない
3. 目的関数が対数周辺尤度の上界に変わり、学習が発散する
4. 入力ごとの近似事後分布が事前分布から離れてよくなり、事前分布から引いた $\mathbf{z}$ が、学習中にデコーダが見た領域と合う保証がなくなる

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 4。**

1. 再構成項だけを見ると、KL 項は復元を邪魔する余計な制約に見えます。確かに復元は楽になりますが、生成は事前分布からのサンプルで行います。復元が正確でも、そのサンプルが妥当なデータになるとは限りません。
2. 通常のオートエンコーダは復元だけで学習するので、損失の形が違うだけに見えます。しかし KL 項こそが、近似事後分布を事前分布につなぎ止めて、事前分布からのサンプルを生成に使える理由になっています。
3. 「KL を外すと ELBO の向きが変わる」と考えたくなります。ただし KL 項を外した目的は ELBO ではなくなるだけで、対数周辺尤度の上界にはなりません。学習が発散する、という話でもありません。
4. 正解です。KL 項は入力ごとの $q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ が事前分布から離れすぎないようにする正則化です。それがないと、$\mathbf{z}$ の分布が事前分布と別の場所に散らばり、生成時のサンプルがデコーダの見慣れない領域に落ちます。

</details>

</div>

<div class="practice" data-answer="1">

**問3.** 2 次元の潜在変数で、エンコーダが $\boldsymbol{\mu}=(1.0,\,0.0)$、分散 $\boldsymbol{\sigma}^2=(1,\,4)$ の対角ガウスを出力した。事前分布 $\mathcal{N}(\mathbf{0},\mathbf{I})$ に対する KL 項の値として最も近いものはどれか（$\ln 4\approx 1.386$）。

1. 約 1.31
2. 約 2.31
3. 2.00
4. 約 0.31

<details class="practice-answer">
<summary>答えと解説</summary>

**正解は 1。**

1. 正解です。各次元について $\frac{1}{2}(\sigma^2+\mu^2-1-\ln\sigma^2)$ を足します。1 次元目は $\frac{1}{2}(1+1-1-0)=0.5$、2 次元目は $\frac{1}{2}(4+0-1-1.386)\approx 0.807$ で、合計は約 1.31 です。
2. $-1$ の項を落とすと 2.31 になります。式の中の $-1$ は事前分布の次元ごとの基準で、平均 0・分散 1 のときに KL が 0 になるために必要です。
3. 対数分散の項 $-\ln\sigma^2$ を忘れると 2.00 になります。分散が 1 から離れたときの罰は、$\sigma^2$ だけでなく対数項との組で決まります。
4. $\sigma^2$ のところへ標準偏差 $\sigma$ を入れると、約 0.31 になります。エンコーダが出力するのが分散か標準偏差かを取り違えた形です。

</details>

</div>
