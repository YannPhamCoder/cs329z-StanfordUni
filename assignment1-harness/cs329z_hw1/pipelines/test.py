import json
dic = {"a":1, "b":2}
tx = json.dump(dic)
print(type(tx))
print(tx)