# 10단계 단위 테스트
import unittest
import numpy as np

"""
1. unittest 모듈
    - Python의 표준 라이브러리
    - 단위 테스트를 작성하고 실행하는 데 사용되는 프레임워크
    - 테스트 케이스를 작성하여 코드의 특정 부분(함수,클래스 등)이 예상대로 작동하는지 확인할 수 있도록 도와준다.
2. 단위 테스트 작성방법
    - unittest.TestCase 클래스를 상속받는 새로운 클래스를 정의한다.
    - 테스트하려는 기능에 대한 메서드를 작성한다. 이 메서드들은 test_로 시작해야 한다.
    - 테스트 메서드 내에서 assertEqual, assertTrue, assertFalse 등의 assertion 메서드를 사용하여 예상 결과와 실제 결과를 비교한다.
    - unittest.main() 함수를 호출하여 테스트를 실행한다. 이 함수는 테스트 케이스를 자동으로 찾아 실행하고, 결과를 출력한다.
3. 수치 미분과 기울기 검증
    - 수치 미분은 실제 기울기와 근사적으로 일치해야 하므로, np.allclose 함수를 사용하여 계산된 기울기와 수치 미분이 거의 같은지 확인한다. np.allclose는 두 배열이 요소별로 거의 같은지 확인하는 함수로, 절대 및 상대 허용 오차를 고려하여 비교한다.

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


def square(x):
    return Square()(x)


def numerical_diff(f, x, eps=1e-4):
    x0 = Variable(x.data - eps)
    x1 = Variable(x.data + eps)
    y0 = f(x0)
    y1 = f(x1)
    return (y1.data - y0.data) / (2 * eps)


# Square 클래스에 대한 단위 테스트
class SquareTest(unittest.TestCase):
    # unittest.TestCase 클래스를 상속받아 새로운 클래스를 정의한다. 
    # 단위 테스트 메서드는 test_로 시작해야 한다. 그래야 unittest가 자동으로 인식하여 실행할 수 있다.
    
    def test_forward(self):
        x = Variable(np.array(2.0))
        y = square(x)
        expected = np.array(4.0)
        self.assertEqual(y.data, expected) # assertEqual 메서드를 사용하여 예상 결과와 실제 결과를 비교한다.

    def test_backward(self):
        x = Variable(np.array(3.0))
        y = square(x)
        y.backward()
        expected = np.array(6.0)
        self.assertEqual(x.grad, expected)

    def test_gradient_check(self):
        x = Variable(np.random.rand(1))
        y = square(x)
        y.backward()
        num_grad = numerical_diff(square, x)
        flg = np.allclose(x.grad, num_grad) # np.allclose 함수를 사용하여 계산된 기울기와 수치 미분이 거의 같은지 확인한다. 
        self.assertTrue(flg) # assertTrue 메서드를 사용하여 flg가 True인지 확인한다. flg가 True이면 계산된 기울기와 수치 미분이 거의 같다는 것을 의미한다.

if __name__ == '__main__':
    unittest.main()
    # unittest.TestCase 클래스를 상속받은 클래스에서 test_로 시작하는 메서드를 자동으로 찾아 실행한다. 테스트 결과는 OK, FAIL, ERROR 등의 형태로 출력된다.