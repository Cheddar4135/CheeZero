# 9단계 함수를 더 편리하게
import numpy as np

"""
1. as_array 함수
    - step.01.py에서 언급했듯 Variable 클래스의 data 속성은 np.ndarray 객체만 받도록 강제하는 것이 좋다. 
    - 이때 함수의 output이 스칼라 값이 될 수 있는데, 이 경우에도 np.ndarray 객체로 변환하여 저장되도록 as_array 함수를 구현한다.
    -isinstance(x, np.ndarray) : 객체 x가 클래스 np.ndarray의 인스턴스인지 확인하는 함수. 
    
2. 파이썬 함수 지원하기
    - 기존에는 Square 클래스를 사용하려면, y = Square()(x)와 같이 Square 클래스의 인스턴스를 생성한 후에 __call__ 메서드를 호출해야 했다. 이는 파이썬스럽지 않다. 
    - 사용자가 square(x)와 exp(x)와 같이 간단하게 함수를 사용할 수 있도록 파이썬 함수를 정의한다. 이 함수들은 사용자 대신 각각 Square 클래스와 Exp 클래스의 인스턴스를 생성하여 입력값에 대해 __call__ 메서드를 호출하는 역할을 한다. 

3. y.grad = np.array(1.0) 생략하기.
    - backward 메서드에서 y.grad가 None인 경우에 자동으로 np.ones_like(self.data)로 초기화하도록 구현한다. 
    - 이렇게 하면, 사용자가 역전파를 시작할 때 y.grad = np.array(1.0)과 같이 명시적으로 설정하지 않아도 된다.
    - np.ones_like(self.data) : self.data와 같은 shape, 타입을 가지면서 모든 원소가 1인 배열을 생성하는 함수.

"""

class Variable:
    def __init__(self, data):
        if data is not None:
            if not isinstance(data, np.ndarray):
                raise TypeError('{} is not supported'.format(type(data)))

        self.data = data
        self.grad = None
        self.creator = None

    def set_creator(self, func):
        self.creator = func

    def backward(self):
        # 역전파를 시작할 때, grad가 None인 경우에는 1로 초기화한다.
        if self.grad is None:
            self.grad = np.ones_like(self.data)

        funcs = [self.creator]
        while funcs:
            f = funcs.pop()
            x, y = f.input, f.output
            x.grad = f.backward(y.grad)

            if x.creator is not None:
                funcs.append(x.creator)


def as_array(x):
    if np.isscalar(x):
        return np.array(x)
    return x


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(as_array(y))
        output.set_creator(self)
        self.input = input
        self.output = output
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


# 개선 부분
def square(x):
    return Square()(x)


def exp(x):
    return Exp()(x)


x = Variable(np.array(0.5))
y = square(exp(square(x)))
y.backward()
print(x.grad)


x = Variable(np.array(1.0))  # OK
x = Variable(None)  # OK
x = Variable(1.0)  # NG