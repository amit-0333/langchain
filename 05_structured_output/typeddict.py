from typing import TypedDict

class Person(TypedDict):
    name : str
    age : int
    weight : float

p1 : Person = {
    'name': "ram",
    'age' : 12,
    'weight' : 34.5
}

print(p1)