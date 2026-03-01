# 8단계 재귀에서 반복문으로
import numpy as np

"""
1. Variable 클래스의 backward 메서드 개선
    - 현재 구현된 backward 메서드는 재귀적으로 함수를 호출하여 역전파를 수행한다. 하지만, 계산 그래프가 깊어질 경우 재귀 호출이 너무 많아져서 스택 오버플로우가 발생할 수 있다. (함수를 재귀적으로 호출할 때마다 중간결과를 스택에 쌓음) 이를 방지하기 위해 backward 메서드를 반복문으로 구현하여 역전파를 수행하도록 개선한다.

    - 개선된 backward 메서드는 다음과 같은 과정을 거친다:
        1. 현재 변수의 creator 함수를 리스트에 추가한다.
        2. 리스트가 빌 때까지 반복하면서, 리스트에서 함수를 하나씩 꺼내어 역전파를 수행한다.
        3. 꺼낸 함수의 입력 변수에 대한 기울기를 계산하여 저장한다.
        4. 입력 변수의 creator 함수가 존재하면, 그 함수를 리스트에 추가하여 계속해서 역전파를 수행한다.

    - 개인적으로 더 직관적이라서 좋다. 다익스트라 같은 일반적인 알고리즘에서도 이런식으로 구현해서 익숙함
"""


class Variable:
    def __init__(self, data):
        self.data = data
        self.grad = None
        self.creator = None

    def set_creator(self, func):
        self.creator = func

    def backward(self):
        funcs = [self.creator]
        while funcs:
            f = funcs.pop()  # 1. Get a function
            x, y = f.input, f.output  # 2. Get the function's input/output
            x.grad = f.backward(y.grad)  # 3. Call the function's backward

            if x.creator is not None:
                funcs.append(x.creator)


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)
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


A = Square()
B = Exp()
C = Square()

x = Variable(np.array(0.5))
a = A(x)
b = B(a)
y = C(b)

# backward
y.grad = np.array(1.0)
y.backward()
print(x.grad)