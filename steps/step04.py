# 4단계 수치 미분
import numpy as np

"""
1. 수치미분
    중앙차분으로 수치미분을 구현한다. eps는 작은 값으로, 1e-4 정도가 적당하다. eps가 너무 크면 정확도가 떨어지고, 너무 작으면 부동소수점 오차로 인해 결과가 불안정해질 수 있다.
2. 수치미분의 단점
    수치미분은 계산량이 많고, eps의 선택에 따라 결과가 불안정해질 수 있다. 또한, 수치미분은 근사값이므로 정확한 미분값과 다를 수 있다. 따라서, 실제로는 역전파 알고리즘을 구현하여 자동미분을 사용하는 것이 일반적이다. 대신 수치미분은 주로 역전파 알고리즘이 올바르게 구현되었는지 검증하는 용도로 사용된다.
"""


class Variable:
    def __init__(self, data):
        self.data = data


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)
        self.input = input
        self.output = output
        return output

    def forward(self, x):
        raise NotImplementedError()


class Square(Function):
    def forward(self, x):
        return x ** 2


class Exp(Function):
    def forward(self, x):
        return np.exp(x)


def numerical_diff(f, x, eps=1e-4):
    x0 = Variable(x.data - eps)
    x1 = Variable(x.data + eps)
    y0 = f(x0)
    y1 = f(x1)
    return (y1.data - y0.data) / (2 * eps)


f = Square()
x = Variable(np.array(2.0))
dy = numerical_diff(f, x)
print(dy)


def f(x):
    A = Square()
    B = Exp()
    C = Square()
    return C(B(A(x)))


x = Variable(np.array(0.5))
dy = numerical_diff(f, x)
print(dy)