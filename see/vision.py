import numpy as np
import cv2
import logging
from logging import info
import mss
from pdb import set_trace as trace
from fastgrab._linux_x11 import screenshot
import pylab
from collections import deque

class Sight():
    """Sight class
    Contains all of the functions which deal with obtaining visual data from the screen.
    """
    def __init__(self):
        """Default settings """
        with mss.mss() as sct:
            self.mon=sct.monitors[1]
            self.monitor=(self.mon['left'],self.mon['top'],1920, 1080)
            self.encode_param=[int(cv2.IMWRITE_JPEG_QUALITY),90]


    def watch(self):
        """Take a screenshot of the defined screen.
            
            By default, region draws a 1080p rectangle from the top left corner
            of your main display.
        """
        # take a full screen screenshot
        x, y, width, height = self.monitor[0],self.monitor[1],1920,1080
        img = np.zeros((height, width, 4), 'uint8')
        screenshot(x,y,img)
        return img

    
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
                top=mon['top']+region[1]
                left=mon['left']+region[0]
                region={"top": top, "left": left, "width": region[2], "height": region[3]}
                img = np.array(sct.grab(region))
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
