# from look.see import Sight
import numpy as np
import logging
from logging import info
import cv2
from time import time
from collections import deque

class Memory():
    def __init__(self, directory):
        self.GAME_DIR=directory.GAME_DIR
        self.GAME=directory.GAME
        self.selected_elements=[]
        self.input_image=None
        self.images=[]
        self.t=0
        self.timestamps=[]
        self.tick=time()
        self.input_data=[]
        self.action_data=[]

    def remember_actions(self):
        image_file = f'img_{str(self.t)}.jpg'
        # write csv line
        com=','
        image_file_string = f'{self.GAME}/{image_file}'+com
        line=f'{image_file_string}'+com.join(map(str, self.input_data))
        self.action_data=np.append(self.action_data,line)
