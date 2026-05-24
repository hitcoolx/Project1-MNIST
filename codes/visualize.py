import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import mynn as nn
from struct import unpack
import gzip

# 加载你训练好的 MLP 模型（这里以 SGD 的最佳模型为例）
model = nn.models.Model_MLP()
model.load_model(r'./best_models/best_model.pickle')   # 若用 Momentum 则改路径

# 测试数据
test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'
with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)
test_imgs = test_imgs / 255.0

logits = model(test_imgs)
pred = np.argmax(logits, axis=1)

# 混淆矩阵
cm = confusion_matrix(test_labs, pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.savefig('confusion_matrix.png')
plt.show()

# 第一层权重可视化（前100个神经元）
W1 = model.layers[0].W  # (784, 600)
fig, axes = plt.subplots(10, 10, figsize=(10, 10))
for i, ax in enumerate(axes.flat):
    if i < W1.shape[1]:
        ax.matshow(W1[:, i].reshape(28, 28), cmap='gray')
    ax.axis('off')
plt.savefig('weights_visualization.png')
plt.show()