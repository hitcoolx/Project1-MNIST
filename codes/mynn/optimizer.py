from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if getattr(layer, 'optimizable', False) and hasattr(layer, 'W'):
                # 权重衰减（L2正则化）
                if layer.weight_decay:
                    layer.W *= (1 - self.init_lr * layer.weight_decay_lambda)
                    layer.b *= (1 - self.init_lr * layer.weight_decay_lambda)
                # 梯度下降更新
                layer.W -= self.init_lr * layer.grads['W']
                layer.b -= self.init_lr * layer.grads['b']
                # 同步 params 字典（以防其他地方使用）
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b

class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu=0.9):
        super().__init__(init_lr, model)
        self.mu = mu
        self.velocities = {}  # 存储每个参数的速度

    def step(self):
        for layer in self.model.layers:
            if getattr(layer, 'optimizable', False) and hasattr(layer, 'W'):
                for key in ['W', 'b']:
                    param_key = f"{id(layer)}_{key}"
                    if param_key not in self.velocities:
                        self.velocities[param_key] = np.zeros_like(getattr(layer, key))
                    # 动量更新
                    self.velocities[param_key] = self.mu * self.velocities[param_key] - self.init_lr * layer.grads[key]
                    # 更新参数
                    setattr(layer, key, getattr(layer, key) + self.velocities[param_key])
                    # 同步 params 字典（如果模型中有使用）
                    if hasattr(layer, 'params') and key in layer.params:
                        layer.params[key] = getattr(layer, key)