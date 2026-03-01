# 1단계 상자로서의 변수
"""
1. 왜 굳이 Variable 클래스를 만들까?
    -Variable 클래스는 단순히 np.ndarray 객체를 감싸는 역할만 수행하지 않는다.(추후 역전파에 필요한 정보도 함께 저장한다.)

    -단순한 값 뿐 아니라, 역전파에 필요한 정보 (예: 함수의 입력값, 출력값, 함수 자체 등)를 함께 저장해 연산 간 연결고리 역할을 한다.

    -이를 통해 계산 그래프를 구성하고, 역전파 시 필요한 정보를 효율적으로 관리하여 자동미분을 가능하게 한다.

2. Variable 클래스의 data 속성
     x = Variable(np.array(1.0))과 같이 np.ndarray 객체만 받도록 강제하는 것이 좋다.(추후 역전파 시 np.ndarray 객체의 연산이 필요하기 때문) 그치만 사용자의 편의를 위해 np.ndarray 객체가 아닌 경우에도 자동으로 np.ndarray 객체로 변환하는 기능을 추가할 수도 있다. (예: x = Variable(1.0)과 같이 스칼라 값을 입력해도 자동으로 np.array(1.0)으로 변환하여 저장하는 기능) -> step9.py에서 as_array 함수로 구현

"""

import numpy as np
class Variable:
    def __init__(self, data):
        self.data = data

data = np.array(1.0)
x = Variable(data)
print(x.data)

x.data = np.array(2.0)
print(x.data)

