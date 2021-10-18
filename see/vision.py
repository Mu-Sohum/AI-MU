import numpy as np
import cv2
import logging
from logging import info
import mss
from pdb import set_trace as trace

class Sight():
    """Sight class
    Contains all of the functions which deal with obtaining visual data from the screen.
    """
    def __init__(self, OS=''):
        """Default settings """
        if OS == 'windows':
            self.monitor={"top": 0, "left": 0, "width": 1920, "height": 1080}
            self.OS='windows'
        else:
            self.monitor={"top": 0, "left": 0, "width": 1920, "height": 1080}
            self.OS='Linux'


    def watch_this_screen(self):
        """Take a screenshot of the defined screen.
            input: dict, region ("top":off_x, "left":y_off, "width":x, "height":y) OR none 
            
            By default, region draws a 1080p rectangle from the top left corner
            of your main display.

            returns cv2 cvtColor(Blue Green Red Alpha to Reg Green Blue) image
        """
        with mss.mss() as sct:
            if self.OS == 'windows':
                img = np.array(sct.grab(self.monitor))
            else:
                self.mon=sct.monitors[1]
                self.monitor={"top": self.mon['top'], "left": self.mon['left'], "width": 1920, "height": 1080}
                img = np.array(sct.grab(self.monitor))
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

    
    def watch_this_region(self, region, OS=''):
        """Take a screenshot of the defined region within the main screen image.
            Note: The first and second elements of the region i.e [0], [1] 
            correspond to x_off, y_off, or "left", "top", and thus need to be reversed
            in order to use the dict syntax of mss.

            input: region, tuple 
            returns numpy array: cv2 cvtColor(Blue Green Red Alpha to Reg Green Blue) image
        """
        with mss.mss() as sct:
            self.mon=sct.monitors[1]
            if OS == 'windows':
                region={"top": region[1], "left": region[0], "width": region[2], "height": region[3]}
                img = np.array(sct.grab(region))
            else:
                mon=self.mon
                # print(self.mon)
                top=mon['top']+region[1]
                # print(f'TOP:{top}')
                left=mon['left']+region[0]
                # print(f'LEFT: {left}')
                # print(f'WIDTH: {region[2]}')
                # print(f'HEIGHT: {region[3]}')
                region={"top": top, "left": left, "width": region[2], "height": region[3]}
                img = np.array(sct.grab(region))
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
