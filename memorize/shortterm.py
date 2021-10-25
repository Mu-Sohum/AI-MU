# from look.see import Sight
import numpy as np
import logging
from logging import info
import cv2
from time import time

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


    def remember_screen(self):
        image = self.input_image
        self.images.append(image)


    def remember_actions(self):
        image_file = f'img_{str(self.t)}.png'
        # write csv line
        com=','
        image_file_string = f'{self.GAME}/{image_file}'+com
        line=f'{image_file_string}'+com.join(map(str, self.input_data))
        self.action_data.append(line)
