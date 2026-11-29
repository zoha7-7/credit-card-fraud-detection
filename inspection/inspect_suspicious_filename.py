import os

root = os.getcwd()

for name in os.listdir(root):
    if "MODEL-TRAINING BRANCH FILES" in name:
        path = os.path.join(root, name)
        print("Suspicious filename:", repr(name))
        print("Exists:", os.path.exists(path))
        if os.path.isfile(path):
            print("Size:", os.path.getsize(path))
