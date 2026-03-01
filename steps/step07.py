# 7. 역전파 자동화
import numpy as np

"""
1. 변수와 함수의 연결
    - Variable 클래스에 creator 속성을 추가하여, 변수를 생성한 함수를 저장할 수 있도록 한다. 이렇게 하면 역전파 시 어떤 함수에서 입력이 생성되었는지 알 수 있다.
    - Function 클래스의 __call__ 메서드에서 output.set_creator(self)를 호출하여, 출력 변수에 자신이 생성자임을 알려준다. 이렇게 하면 역전파 시 출력 변수에서 creator를 통해 함수를 찾아갈 수 있다.

2. Variable 클래스의 backward 메서드
    - Variable 클래스에 backward 메서드를 추가하여, 역전파를 자동으로 수행할 수 있도록 한다. backward 메서드는 다음과 같은 과정을 거친다:
        1. 현재 변수의 creator 함수를 가져온다.
        2. creator 함수가 존재하면, 그 함수의 입력 변수를 가져온다.
        3. creator 함수의 backward 메서드를 호출하여 입력 변수의 기울기를 계산한다.
        4. 입력 변수의 backward 메서드를 재귀적으로 호출하여, 더 이전 단계로 역전파를 계속한다.

    - 이렇게 하면 사용자는 역전파를 수행할 때 단순히 출력 변수에서 backward 메서드를 호출하기만 하면 된다. 예를 들어, y.backward()와 같이 호출하면, y에서 시작하여 역전파가 자동으로 수행되어 입력 변수들의 기울기가 계산된다.
"""

class Variable:
    def __init__(self, data):
        self.data = data
        self.grad = None
        self.creator = None

    def set_creator(self, func):
        self.creator = func

    def backward(self):
        f = self.creator  # 1. 앞의 함수를 가져온다.
        if f is not None:
            x = f.input  # 2. 함수의 입력을 가져온다. (Variable 클래스의 인스턴스)
            x.grad = f.backward(self.grad)  # 3. 함수의 backward 메서드를 호출하여 입력의 기울기를 계산해 x.grad에 저장한다.
            x.backward() # 4. 입력 변수의 backward 메서드를 재귀적으로 호출한다. (입력 변수에서 또 creator가 있다면, 그 함수의 backward가 호출된다.)


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)      # 출력 변수를 Variable 클래스의 인스턴스로 감싼다
        output.set_creator(self)  # 인스턴스의 creator 속성에 자신을 설정한다.
        self.input = input        
        self.output = output  # 인스턴스를 자신의 output 속성에 저장한다.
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

#forward
x = Variable(np.array(0.5))
a = A(x)
b = B(a)
y = C(b)

# backward
y.grad = np.array(1.0)
y.backward() # y에서 시작하여 역전파가 자동으로 재귀적으로 수행되어 입력 변수들의 기울기가 계산된다.
print(x.grad)