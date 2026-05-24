from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                # 自定义初始化：均值为0，标准差为0.01
                init_method = lambda size: np.random.normal(0, 0.01, size=size)
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i+1], initialize_method=init_method)
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)
    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)


        

class Model_CNN_Simple(Layer):
    """Minimal CNN with automatic flatten dimension."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = conv2D(1, 8, kernel_size=3, stride=1, padding=1)
        self.relu = ReLU()
        self.pool = MaxPool2d(kernel_size=2, stride=2)
        self.fc = None          # 延迟初始化
        self.num_classes = num_classes
        self.param_layers = [self.conv]   # fc 稍后加入

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(-1, 1, 28, 28)
        out = self.conv(X)
        out = self.relu(out)
        out = self.pool(out)
        # 保存形状用于反向传播
        self._conv_out_shape = out.shape
        flat = out.reshape(out.shape[0], -1)
        # 动态创建全连接层
        if self.fc is None:
            flat_dim = flat.shape[1]
            self.fc = Linear(flat_dim, self.num_classes)
            self.param_layers.append(self.fc)   # 加入优化器遍历列表
        out = self.fc(flat)
        return out

    def backward(self, loss_grad):
        grad = loss_grad
        grad = self.fc.backward(grad)
        grad = grad.reshape(self._conv_out_shape)
        grad = self.pool.backward(grad)
        grad = self.relu.backward(grad)
        grad = self.conv.backward(grad)
        return grad

    @property
    def layers(self):
        return self.param_layers

    def save_model(self, save_path):
        if self.fc is None:
            raise RuntimeError("Model not initialized (forward not called yet)")
        param_list = [self.conv.params, self.fc.params]
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def load_model(self, load_path):
        with open(load_path, 'rb') as f:
            params = pickle.load(f)
        self.conv.params = params[0]
        self.conv.W = self.conv.params['W']
        self.conv.b = self.conv.params['b']
        # 注意：加载时 fc 可能还未创建，但我们可以先保存参数，在第一次 forward 时使用
        # 简单起见，先假设 fc 已经存在。如果还没创建，可以先保存参数供后续使用。
        # 为了方便，我们可以在 load 时也创建 fc（使用保存的参数形状）。
        # 这里简化：要求 load 前模型已经 forward 过一次（即 fc 已存在）。实际使用中可先传入一个 dummy batch 初始化。
        self.fc = Linear(params[1]['W'].shape[0], params[1]['W'].shape[1])
        self.fc.params = params[1]
        self.fc.W = self.fc.params['W']
        self.fc.b = self.fc.params['b']
        self.param_layers.append(self.fc)