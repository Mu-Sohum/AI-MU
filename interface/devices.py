#!/usr/bin/env python
import sys
import array
from fastai.vision.all import *
import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.io import imread
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from inputs import get_gamepad
import math
import threading
from pathlib import PurePath
import cv2
import logging
from logging import info
from pyPS4Controller.controller import Controller

from pdb import set_trace as trace

#TODO: implement pyPS4Controller https://pypi.org/project/pyPS4Controller/
class PS4Controller(Controller):

    def __init__(self, **kwargs):
        Controller.__init__(self, **kwargs)
        


controller = PS4Controller(interface="/dev/input/js0", connecting_using_ds4drv=False)

class XboxController(object):
    MAX_TRIG_VAL = math.pow(2, 8)
    MAX_JOY_VAL = math.pow(2, 15)

    def __init__(self):

        self.LeftJoystickY = 0
        self.LeftJoystickX = 0
        self.RightJoystickY = 0
        self.RightJoystickX = 0
        self.LeftTrigger = 0
        self.RightTrigger = 0
        self.LeftBumper = 0
        self.RightBumper = 0
        self.A = 0
        self.X = 0
        self.Y = 0
        self.B = 0
        self.LeftThumb = 0
        self.RightThumb = 0
        self.Back = 0
        self.Start = 0
        self.LeftDPad = 0
        self.RightDPad = 0
        self.UpDPad = 0
        self.DownDPad = 0

        self._monitor_thread = threading.Thread(target=self._monitor_controller, args=())
        self._monitor_thread.daemon = True
        self._monitor_thread.start()


    def read(self):
        ljx=self.LeftJoystickX
        ljy=self.LeftJoystickY
        rjx=self.RightJoystickX
        rjy=self.RightJoystickY
        a=self.A
        x=self.X
        y=self.Y
        b=self.B
        lth=self.LeftThumb
        rth=self.RightThumb
        back=self.Back
        start=self.Start
        up=self.UpDPad
        down=self.DownDPad
        left=self.LeftDPad
        right=self.RightDPad
        rb=self.RightBumper
        lb=self.LeftBumper
        rt=self.RightTrigger
        lt=self.LeftTrigger


        return [
            ljx,ljy,lth, # Left Analogue Stick controls [0,1,2]
            rjx,rjy,rth, # Right Analogue Stick controls [3,4,5]
            lb,lt, # Left Button, Left Trigger [6,7]
            rb,rt, # Right button, Right Trigger [8,9]
            up,down,left,right, # DPad buttons as named [10,11,12,13]
            x,y,a,b, # West, North, South, East buttons [14,15,16,17]
            start,back] # Start, Back buttons [18,19]


    def _monitor_controller(self):
        while True:
            events = get_gamepad()
            for event in events:
                if event.code == 'ABS_Y':
                    self.LeftJoystickY = event.state / XboxController.MAX_JOY_VAL # normalize between -1 and 1
                elif event.code == 'ABS_X':
                    self.LeftJoystickX = event.state / XboxController.MAX_JOY_VAL # normalize between -1 and 1
                elif event.code == 'ABS_RY':
                    self.RightJoystickY = event.state / XboxController.MAX_JOY_VAL # normalize between -1 and 1
                elif event.code == 'ABS_RX':
                    self.RightJoystickX = event.state / XboxController.MAX_JOY_VAL # normalize between -1 and 1
                elif event.code == 'ABS_Z':
                    self.LeftTrigger = event.state / XboxController.MAX_TRIG_VAL # normalize between 0 and 1
                elif event.code == 'ABS_RZ':
                    self.RightTrigger = event.state / XboxController.MAX_TRIG_VAL # normalize between 0 and 1
                elif event.code == 'BTN_TL':
                    self.LeftBumper = event.state
                elif event.code == 'BTN_TR':
                    self.RightBumper = event.state
                elif event.code == 'BTN_SOUTH':
                    self.A = event.state
                elif event.code == 'BTN_NORTH':
                    self.X = event.state
                elif event.code == 'BTN_WEST':
                    self.Y = event.state
                elif event.code == 'BTN_EAST':
                    self.B = event.state
                elif event.code == 'BTN_THUMBL':
                    self.LeftThumb = event.state
                elif event.code == 'BTN_THUMBR':
                    self.RightThumb = event.state
                elif event.code == 'BTN_SELECT':
                    self.Back = event.state
                elif event.code == 'BTN_START':
                    self.Start = event.state

                # DPad Buttons require special handling
                elif event.code == "ABS_HAT0Y" and event.state == -1:
                    self.UpDPad = 1
                elif event.code == 'ABS_HAT0Y' and event.state == 1:
                    self.DownDPad = 1
                
                elif event.code == 'ABS_HAT0Y' and event.state == 0:
                    self.UpDPad = 0
                    self.DownDPad = 0

                elif event.code == 'ABS_HAT0X' and event.state == -1:
                    self.LeftDPad = 1
                elif event.code == 'ABS_HAT0X' and event.state == 1:
                    self.RightDPad = 1
                
                elif event.code == 'ABS_HAT0X' and event.state == 0:
                    self.LeftDPad = 0
                    self.RightDPad = 0