# 6단계 수동 역전파
import numpy as np

"""
1. gradient(기울기) 저장
    - Variable 클래스에 grad 속성을 추가하여, 역전파 시 계산된 기울기를 저장할 수 있도록 한다.
    - 기울기(gradient)란 벡터나 행렬 등 다변수에 대한 미분을 말한다. 예를 들어, 함수 f(x, y) = x^2 + y^2의 경우, x에 대한 기울기는 ∂f/∂x = 2x이고, y에 대한 기울기는 ∂f/∂y = 2y이다. 
    - grad 속성은 역전파 계산 시 각 변수에 대한 기울기를 저장하는 역할을 한다. 역전파 계산이 끝난 후에는 grad 속성에 최종적으로 계산된 기울기가 저장된다.
2. 입력값 저장
    - Function 클래스의 __call__ 메서드에서 입력값을 self.input에 저장한다. 이렇게 하면 역전파 시 입력값에 접근할 수 있다.

3. backward 메서드
    - Function 클래스에 backward 메서드를 만든다.
    - backward는
        👉 출력의 기울기(dy) 를 받아서 
        👉 입력의 기울기(dx) 를 계산해 돌려준다.
        이를 위해, 순전파 함수의 도함수를 이용하여 입력의 기울기를 계산해 dy와 곱해준다. 예를 들어, y = x^2라는 순전파 함수가 있을 때, Square.backward(dy)는 dy/dx = 2x 이므로, dx = dy * 2x 를 반환한다.
    - 예를들어 y = x^2라는 순전파 함수가 있을때, 
        Square.backward(dy)는
        👉 dy/dx = 2x 이므로, 
        👉 dx = dy * 2x 를 반환한다. 
    - 수식 주의
        dy가 의미하는 건, 단순히 dy/dx의 분자가 아님
        정확히는 출력에서 입력 쪽으로 전파된 기울기를 의미함. 이 기울기와 각 함수의 도함수를 곱해야 입력쪽의 기울기가 계산된다.

        x -> [Squeare] -> y (순전파)가 있을 때, 역전파에서는 y에서 x로 기울기가 전파된다. 
        dy/dx <- [Square.backward] <- dy
        만약 x=3이고 dy=5라면, 
        dx = dy * 2x  5 * (2 * 3) = 30 이다.
        즉 출력쪽에서 온 기울기 5가 역전파 계산 후 입력쪽의 기울기 30으로 증폭되었고 해석할 수 있다.
"""
class Variable:
    def __init__(self, data):
        self.data = data
        self.grad = None


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)
        self.input = input
        return output

    def forward(self, x):
        raise NotImplementedError()

    def backward(self, gy):
        raise NotImplementedError()


class Square(Function):
    def forward(self, x):
        y = x ** 2
        return y

    def backward(self, gy):
        x = self.input.data
        gx = 2 * x * gy
        return gx


class Exp(Function):
    def forward(self, x):
        y = np.exp(x)
        return y

    def backward(self, gy):
        x = self.input.data
        gx = np.exp(x) * gy
        return gx


A = Square()
B = Exp()
C = Square()


# 순전파 진행, __call__메서드 내용이 실행되며, 이때 자동으로 입력값이 self.input에 저장되고, forward 메서드가 호출되어 계산이 수행된다.
x = Variable(np.array(0.5))
a = A(x)
b = B(a)
y = C(b)

# 역전파 진행, backward 메서드가 호출되며, 이때 맨 끝 출력의 기울기인 y.grad가 1.0으로 설정되고, 각 함수의 backward 메서드가 순차적으로 호출되어 입력의 기울기가 계산된다.
y.grad = np.array(1.0)
b.grad = C.backward(y.grad)
a.grad = B.backward(b.grad)
x.grad = A.backward(a.grad)

#최종적으로 입력 x의 기울기인 x.grad가 계산되어 출력된다.
print(x.grad)