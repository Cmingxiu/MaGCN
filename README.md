# MaGCN: Motion-Aware Spatial-Temporal Graph Convolutional Network for Human Motion Prediction

[//]: # (Official implementation of [MaGCN: Motion-Aware Spatial-Temporal Graph Convolutional Network for Human Motion Prediction]&#40;assets/07627.pdf&#41; )

[//]: # ([\[PDF\]]&#40;src/04504.pdf&#41;  [\[Supp\]]&#40;src/04504-supp.pdf&#41; [\[Demo\]]&#40;https://youtu.be/bBLhNwoGjzM&#41;)

[//]: # ()
[//]: # ([comment]: <> &#40;[PDF]&#40;&#41; [Supp]&#40;&#41; [Demo]&#40;&#41;&#41;)

[//]: # ()
[//]: # ([comment]: <> &#40;[\[PDF\]]&#40;assets/07627.pdf&#41;  [\[Supp\]]&#40;assets/07627-supp.pdf&#41;&#41;)

[//]: # (## Authors)

[//]: # (1. [Tiezheng Ma]&#40;https://github.com/705062791&#41;, School of Computer Science and Engineering, South China University of Technology, China, [mtz705062791@gmail.com]&#40;mailto:mtz705062791@gmail.com&#41;)

[//]: # (2. [Yongwei Nie]&#40;https://nieyongwei.net&#41;, School of Computer Science and Engineering, South China University of Technology, China, [nieyongwei@scut.edu.cn]&#40;mailto:nieyongwei@scut.edu.cn&#41;)

[//]: # (3. [Chengjiang Long]&#40;http://www.chengjianglong.com&#41;, Meta Reality Labs, USA, [clong1@fb.com]&#40;mailto:clong1@fb.com&#41;)

[//]: # (4. [Qing Zhang]&#40;http://zhangqing-home.net/&#41;, School of Computer Science and Engineering, Sun Yat-sen University, China, [zhangqing.whu.cs@gmail.com]&#40;mailto:zhangqing.whu.cs@gmail.com&#41;)

[//]: # (5. [Guiqing Li]&#40;http://www2.scut.edu.cn/cs/2017/0629/c22284a328097/page.htm&#41;, School of Computer Science and Engineering, South China University of Technology, China, [ligq@scut.edu.cn]&#40;mailto:ligq@scut.edu.cn&#41;)

[comment]: <> (3. [Chengjiang Long]&#40;http://www.chengjianglong.com&#41;, [cjfykx@gmail,com]&#40;mailto:cjfykx@gmail,com&#41;)
## Abstract
######  &nbsp;&nbsp;&nbsp;  

Human motion prediction fundamentally involves modeling human dynamics, which requires capturing both the spatial correlations among joints and the temporal evolution of movements. Although graph convolutional networks have demonstrated remarkable effectiveness in this task, existing methods typically adopt a unified motion-shared adjacency matrix to model the spatial relationships of all motions. However, this approach overlooks the heterogeneity among different motions and thus fails to effectively capture motion-specific spatial dependencies. Moreover, the widely used discrete cosine transform for temporal encoding often suffers from information loss. To address these limitations, we propose a motion-aware spatial-temporal graph convolutional network, referred to as MaGCN. Specifically, we introduce a masked joint reconstruction as an auxiliary task to dynamically construct refined adjacency matrices, enabling explicit modeling of spatial relationships conditioned on different motion patterns. In addition, we design a cross-frame feature aggregation module that leverages multi-scale one-dimensional convolutions to simultaneously capture short-term motion details and long-term motion trends, thereby enhancing temporal modeling capability. Extensive experiments conducted on the H3.6M, CMU, and 3DPW datasets demonstrate that MaGCN consistently improves prediction performance over baseline methods, validating the effectiveness and superiority of the proposed approach.

## Overview

![MaGCN](./src/framework.png)

## Dependencies

* Pytorch 2.51+cu121
* Python 3.11.0
* Nvidia RTX 3080

## DataSet
[Human3.6m](http://vision.imar.ro/human3.6m/description.php) in exponential map can be downloaded from [here](http://www.cs.stanford.edu/people/ashesh/h3.6m.zip).

[CMU mocap](http://mocap.cs.cmu.edu/) was obtained from the [repo](https://github.com/chaneyddtt/Convolutional-Sequence-to-Sequence-Model-for-Human-Dynamics) of ConvSeq2Seq paper.

[3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) from their official website.

## Train
+ Train on Human3.6M:

`
python main_h36m.py
  --data_dir
[dataset path]
--input_n
10
--output_n
25
--lr_now
0.0001
--epoch
100
--test_sample_num
-1
  `

+ Train on CMU-MoCap:

`
python main_cmu.py
  --data_dir
[dataset path]
--input_n
10
--output_n
25
--lr_now
0.0001
--epoch
100
--test_sample_num
-1
`

+ Train on 3DPW:

`python main_3dpw.py
  --data_dir
[dataset path]
--input_n
10
--output_n
30
--lr_now
0.0001
--epoch
100
--test_sample_num
-1
`
After training, the checkpoint is saved in `./checkpoint/`.
## Test
Add `--is_eval` after the above training commands. 

The test result will be saved in `./checkpoint/`.



## Acknowledgments
Our code is based on [PGBIG](https://github.com/705062791/PGBIG) 

[comment]: <> (Some of our evaluation code and data process code was adapted/ported from [LearnTrajDep]&#40;https://github.com/wei-mao-2019/LearnTrajDep&#41; by [Wei Mao]&#40;https://github.com/wei-mao-2019&#41;. )

## Licence
MIT
