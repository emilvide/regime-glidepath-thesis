import math

from pycel.excellib import _numerics
from pycel.excelutil import DIV0


def stdev(*args):
    data = _numerics(*args)
    if isinstance(data, str):
        return data
    if len(data) < 2:
        return DIV0
    mean = sum(data) / len(data)
    return math.sqrt(sum((x - mean) ** 2 for x in data) / (len(data) - 1))
