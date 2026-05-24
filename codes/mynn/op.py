from abc import abstractmethod
import numpy as np

def xavier_init(size, gain=1.0):
    """
    Xavier initialization for weight tensors.
    For linear layer: size = (in_dim, out_dim)
    For conv layer: size = (out_channels, in_channels, kH, kW)
    gain: recommended 1.0 for ReLU (use sqrt(2) for ReLU, but 1 is fine)
    """
    if len(size) == 2:  # Linear
        fan_in, fan_out = size
    elif len(size) == 4:  # Conv2D
        fan_in = size[1] * size[2] * size[3]   # in_channels * kH * kW
        fan_out = size[0] * size[2] * size[3]  # out_channels * kH * kW
    else:
        raise ValueError("Unsupported tensor dimension")
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return np.random.normal(0, std, size=size)

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=xavier_init, weight_decay=False, weight_decay_lambda=1e-8):
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim))
        self.b = initialize_method(size=(1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return np.dot(X, self.W) + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        # grad: [batch_size, out_dim]
        # 计算对输入的梯度
        grad_input = np.dot(grad, self.W.T)  # [batch_size, in_dim]
        # 计算对W和b的梯度
        self.grads['W'] = np.dot(self.input.T, grad)  # [in_dim, out_dim]
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)  # [1, out_dim]
        return grad_input
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=None, weight_decay=False, weight_decay_lambda=1e-8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        
        # 如果没有提供初始化方法，默认使用 Xavier 初始化
        if initialize_method is None:
            initialize_method = xavier_init   # 确保顶部定义了 xavier_init
        
        self.W = initialize_method(size=(out_channels, in_channels, self.kernel_size[0], self.kernel_size[1]))
        self.b = np.zeros((1, out_channels))   # 偏置初始化为 0
        
        self.grads = {'W': None, 'b': None}
        self.params = {'W': self.W, 'b': self.b}
        self.input = None
        self.optimizable = True

        
    def __call__(self, X):
        return self.forward(X)
    
    def forward(self, X):
        """
        X: [batch, in_channels, H, W]
        输出: [batch, out_channels, H_out, W_out]
        """
        batch, in_c, H, W = X.shape
        out_c, in_c2, k_h, k_w = self.W.shape
        assert in_c == in_c2
        
        stride = self.stride
        # 简化: 暂时只支持 padding=0, stride=1，但代码支持任意 stride
        H_out = (H - k_h) // stride + 1
        W_out = (W - k_w) // stride + 1
        
        output = np.zeros((batch, out_c, H_out, W_out))
        
        # 循环实现卷积
        for b in range(batch):
            for oc in range(out_c):
                for i in range(H_out):
                    h_start = i * stride
                    h_end = h_start + k_h
                    for j in range(W_out):
                        w_start = j * stride
                        w_end = w_start + k_w
                        window = X[b, :, h_start:h_end, w_start:w_end]  # [in_c, k_h, k_w]
                        output[b, oc, i, j] = np.sum(window * self.W[oc]) + self.b[0, oc]
        
        self.input = X
        return output
    
    def backward(self, grads):
        """
        grads: [batch, out_channels, H_out, W_out] (来自上层的梯度)
        需要计算:
            grad_input: 对 X 的梯度，形状同 X
            grad_W: 对 W 的梯度，形状同 W
            grad_b: 对 b 的梯度，形状 (1, out_channels)
        """
        batch, out_c, H_out, W_out = grads.shape
        _, in_c, H_pad, W_pad = self.input.shape
        kH, kW = self.W.shape[2], self.W.shape[3]

        grad_X_pad = np.zeros_like(self.input)
        grad_W = np.zeros_like(self.W)
        # 关键修复：grad_b 形状 (1, out_c)
        grad_b = np.sum(grads, axis=(0, 2, 3), keepdims=True)  # (1, out_c, 1, 1)
        grad_b = grad_b.reshape(1, -1)                         # (1, out_c)

        for b in range(batch):
            for oc in range(out_c):
                for i in range(H_out):
                    for j in range(W_out):
                        h_start = i * self.stride
                        h_end = h_start + kH
                        w_start = j * self.stride
                        w_end = w_start + kW
                        g = grads[b, oc, i, j]
                        window = self.input[b, :, h_start:h_end, w_start:w_end]
                        grad_W[oc] += g * window
                        grad_X_pad[b, :, h_start:h_end, w_start:w_end] += g * self.W[oc]

        if self.padding > 0:
            grad_X = grad_X_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            grad_X = grad_X_pad

        self.grads['W'] = grad_W
        self.grads['b'] = grad_b
        return grad_X
    
    def clear_grad(self):
        self.grads = {'W': None, 'b': None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True  # 默认包含 softmax
        self.probs = None
        self.labels = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        # / ---- your codes here ----/
        batch_size = predicts.shape[0]
        # 如果有 softmax，则计算概率
        if self.has_softmax:
            self.probs = softmax(predicts)  # 使用已有的 softmax 函数
        else:
            self.probs = predicts
        self.labels = labels
        
        # 获取每个样本对应真实类别的概率
        batch_indices = np.arange(batch_size)
        correct_probs = self.probs[batch_indices, labels]
        # 计算交叉熵损失，取平均
        loss = -np.mean(np.log(correct_probs + 1e-12))  # 加小量防 log(0)
        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        # / ---- your codes here ----/
         # 计算梯度 dL/d predicts
        batch_size = self.probs.shape[0]
        # 创建 one-hot 编码
        one_hot = np.zeros_like(self.probs)
        one_hot[np.arange(batch_size), self.labels] = 1
        # 梯度 = (probs - one_hot) / batch_size
        self.grads = (self.probs - one_hot) / batch_size
        # Then send the grads to model for back propagation
        if self.model is not None:
            self.model.backward(self.grads)
        return self.grads
       
       

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
class MaxPool2d(Layer):
    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.optimizable = False
        self.input = None
        self.mask = None

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        batch, C, H, W = X.shape
        kH, kW = self.kernel_size
        s = self.stride
        H_out = (H - kH) // s + 1
        W_out = (W - kW) // s + 1
        out = np.zeros((batch, C, H_out, W_out))
        mask = np.zeros((batch, C, H, W), dtype=bool)
        for b in range(batch):
            for c in range(C):
                for i in range(H_out):
                    for j in range(W_out):
                        h_start = i * s
                        h_end = h_start + kH
                        w_start = j * s
                        w_end = w_start + kW
                        window = X[b, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(window)
                        out[b, c, i, j] = max_val
                        pos = np.argmax(window)
                        pos_h = pos // kW
                        pos_w = pos % kW
                        mask[b, c, h_start+pos_h, w_start+pos_w] = True
        self.input = X
        self.mask = mask
        return out

    def backward(self, grad):
        batch, C, H_out, W_out = grad.shape
        kH, kW = self.kernel_size
        s = self.stride
        grad_input = np.zeros_like(self.input)
        for b in range(batch):
            for c in range(C):
                for i in range(H_out):
                    for j in range(W_out):
                        h_start = i * s
                        h_end = h_start + kH
                        w_start = j * s
                        w_end = w_start + kW
                        # 找到最大值位置（使用mask）
                        mask_win = self.mask[b, c, h_start:h_end, w_start:w_end]
                        pos = np.unravel_index(np.argmax(mask_win), mask_win.shape)
                        grad_input[b, c, h_start+pos[0], w_start+pos[1]] += grad[b, c, i, j]
        return grad_input