## 大脑癌症诊断项目简介

**项目数据集链接：** [点击这里](https://www.kaggle.com/datasets/hamzahabib47/brain-cancer-detection-mri-images?resource=download)


**基础版：**
- Dataset_conversion.ipynb（数据集的转换）
- train_simple_gpu（train_simple_cpu即是将数据和模型在cpu下训练）

*model_pth* 里面包含的是训练生成的权重文件。

### 运行项目前需要先搭建好项目环境
- 安装PyTorch深度学习框架
- 安装tqdm、tensorboardX包(终端输入pip install 包名)


**项目结构：**
- train.py（可以采用一些用于分类的网络进行训练，比如 resnet18）
- utils.py（里面有一些用于辅助的函数，比如计算准确度等）
- test.ipynb（用测试集查看训练后的模型精确度如何，并给出推理可视化）

### 项目运行说明
**需要先运行train.py生成report和run文件夹**
*report* 下面为我们训练得到的权重文件和训练记录，*run* 下面为可以使用 tensorboard 可视化的文件（使用方式为在终端输入 tensorboard --logdir=runs\New_Brain_Cancer_Dataset\resnet18\seed33，logdir=后面的为文件夹，里面含有一个 events 即可），*models* 里面为一些网络，比如：resnet、mobilenet等。

**项目运行方式：**
1. 运行 *Dataset_conversion.ipynb* 数据集转换完成。
2. 运行 *train.py* 训练，会生成对应的report和run文件夹下的内容，里面包含权重文件以及loss记录等。
3. 运行 *test.ipynb* 推理并可视化，计算模型在测试集上的精确度，并输入一张图像可以推理出属于哪种类别。
4. 运行 *val.py*查看模型参数量大小与算子
   示例：python val.py --model_names shufflenetv2 --classes_num 2 --input_size 1 3 224 224 --use_thop
