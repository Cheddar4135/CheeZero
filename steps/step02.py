# 2단계 변수를 낳는 함수
"""
1. callable object
    __call__ 메서드를 구현한 객체는 함수처럼 호출할 수 있다.
    
2. forward 메서드
    Function 클래스의 forward 메서드는 실제 계산을 수행하는 메서드로, 각 함수마다 구현이 달라진다. NotImplementedError는 추상 메서드로, Function 클래스를 상속받는 클래스에서 반드시 forward 메서드를 오버라이드하여 구현해야 한다는 것을 명시한다.

3. 객체의 타입 출력 <class '...'>
    Variable 클래스의 인스턴스 y의 타입을 출력하면 <class '__main__.Variable'>이 출력된다. 
    이는 내부적으로 repr(type(y))가 호출되어, type 객체의 __repr__ 메서드가 반환하는 문자열이 출력된 것이다. type 객체의 __repr__ 메서드는 <class '모듈이름.클래스이름'> 형식의 문자열을 반환한다. 따라서 <class '__main__.Variable'>은 Variable 클래스가 현재 실행 중인 모듈 __main__에서 정의된 클래스임을 나타낸다.

    
"""
import numpy as np

class Variable:
    def __init__(self, data):
        self.data = data


class Function:
    def __call__(self, input):
        x = input.data
        y = self.forward(x)
        output = Variable(y)
        return output

    def forward(self, in_data):
        raise NotImplementedError()


class Square(Function):
    def forward(self, x):
        return x ** 2


x = Variable(np.array(10))  # 클래스명 뒤에 ()를 붙이면 생성자 메서드 __init__이 호출되며, 결과물인 instance가 반환된다.

f = Square()    # Square 클래스의 인스턴스 f가 생성된다. 이 때, Square 클래스는 Function 클래스를 상속받았기 때문에, Function 클래스의 __call__ 메서드를 사용할 수 있다.

y = f(x)    # Square 클래스의 __call__ 메서드가 호출된다. 이 메서드는 입력값 x를 받아서 forward 메서드를 호출한다. forward 메서드는 x의 제곱을 계산하여 반환한다. 반환된 값은 Variable 클래스의 인스턴스로 감싸져서 output 변수에 저장된다. 최종적으로 y에는 Variable 클래스의 인스턴스가 저장된다.

print(type(y))  # 출력: <class '__main__.Variable'> 즉 y는 Variable 클래스의 인스턴스임을 알 수 있다.

print(y.data)   # 100이 출력된다.