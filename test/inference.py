import random as r
import time
# from base.getkeys import key_check
# import pydirectinput
# import keyboard
import time
import cv2
# from base.grabscreen import grab_screen
# from base.directkeys import PressKey, ReleaseKey, W, D, A
from fastai.vision.all import *
# import pyautogui as c
from pathlib import Path
import pdb
APP_DIR=Path(__file__).parents[0]
start_time = time.time()
model=input("?.pkl: ")
DATA_DIR=APP_DIR / "memory" / "trained" / f"{model}"
def label_func(x): return x.parent.name
print('Loading mu0...')
learn_inf = load_learner(DATA_DIR.as_posix())
print("mu0 loaded.")
GAME=input('Game number: ')
LABEL=input('Action: ')
label=input('Label: ')
imid=input('Image ID: ')
FILE_DIR=APP_DIR / 'data' / f'GAME_{GAME}' / f'{LABEL}' / f'H7-{label}{imid}.jpg'
FILE=FILE_DIR.as_posix()
print(f'Selected file: {FILE}')
print('Performing inference...')
test = learn_inf.predict(FILE)
print('Done.')
print("--- %s seconds ---" % (time.time() - start_time))
print(test[0])
