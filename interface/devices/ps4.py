
from pyPS4Controller.controller import Controller
from pyPS4Controller.event_mapping.DefaultMapping import DefaultMapping
import threading
from pdb import set_trace as trace
import math

class PS4Controller(Controller):
    """PlayStation DualShock 4 Controller object
    usage: Initialise a new Controller object
    listen to controller using controller.read()
    plot/store data stream
    
    outputs: Array of length 20, the main buttons and the activation values.
    Note that the button names are the same as for the XBoxController.
    This is because in general the button names are shorter"""
    MAX_TRIG_VAL = math.pow(2, 8)
    MAX_JOY_VAL = math.pow(2, 15)

    def __init__(self, **kwargs):
        Controller.__init__(self, **kwargs)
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
    # ButtonSouth
    def on_x_press(self):
        self.A=1
        # trace()
    def on_x_release(self):
        self.A=0

    # # ButtonNorth
    def on_triangle_press(self):
        self.Y=1
    def on_triangle_release(self):
        self.Y=0

    # # ButtonEast
    def on_circle_press(self):
        self.B=1
    def on_circle_release(self):
        self.B=0

    # # ButtonWest
    def on_square_press(self):
        self.X=1
    def on_square_release(self):
        self.X=0

    # # LeftBumper
    def on_L1_press(self):
        self.LeftBumper=1
    def on_L1_release(self):
        self.LeftBumper=0

    # # LeftTrigger
    def on_L2_press(self, value):
         self.LeftTrigger=value / PS4Controller.MAX_TRIG_VAL
    def on_L2_release(self):
        self.LeftTrigger=0

    # # RighBumper
    def on_R1_press(self):
        self.RightBumper=1
    def on_R1_release(self):
        self.RightBumper=0

    # # RightTrigger
    def on_R2_press(self, value):
         self.RightTrigger=value / PS4Controller.MAX_TRIG_VAL
    def on_R2_release(self):
        self.RightTrigger=0

    # # Up
    def on_up_arrow_press(self):
        self.UpDPad=1
    # # Down
    def on_down_arrow_press(self):
        self.DownDPad=1
    # # Left
    def on_left_arrow_press(self):
        self.LeftDPad=1
    # # Right
    def on_right_arrow_press(self):
        self.RightDPad=1

    def on_left_right_arrow_release(self):
        self.RightDPad=0
        self.LeftDPad=0
    def on_up_down_arrow_release(self):
        self.UpDPad=0
        self.DownDPad=0

    # # LeftJoystickY-+0
    def on_L3_up(self, value):
        self.LeftJoystickY=value / PS4Controller.MAX_JOY_VAL
    def on_L3_down(self, value):
        self.LeftJoystickY=value / PS4Controller.MAX_JOY_VAL
    def on_L3_y_at_rest(self):
    #     """L3 joystick is at rest after the joystick was moved and let go off"""
        self.LeftJoystickY=0

    # # LeftJoystickX-+0
    def on_L3_left(self, value):
        self.LeftJoystickX=value / PS4Controller.MAX_JOY_VAL
    def on_L3_right(self, value):
        self.LeftJoystickX=value / PS4Controller.MAX_JOY_VAL
    def on_L3_x_at_rest(self):
    #     """L3 joystick is at rest after the joystick was moved and let go off"""
        self.LeftJoystickX=0

    # # LeftThumb
    def on_L3_press(self):
    #     """L3 joystick is clicked. This event is only detected when connecting without ds4drv"""
        self.LeftThumb=1
    def on_L3_release(self):
    #     """L3 joystick is released after the click. This event is only detected when connecting without ds4drv"""
        self.LeftThumb=0

    # # RightJoystickY-+0
    def on_R3_up(self, value):
        self.RightJoystickY=value / PS4Controller.MAX_JOY_VAL
    def on_R3_down(self, value):
        self.RightJoystickY=value / PS4Controller.MAX_JOY_VAL
    def on_R3_y_at_rest(self):
    #     """R3 joystick is at rest after the joystick was moved and let go off"""
        self.RightJoystickY=0

    # # RightJoystickX-+
    def on_R3_left(self, value):
        self.RightJoystickX=value / PS4Controller.MAX_JOY_VAL
    def on_R3_right(self, value):
        self.RightJoystickX=value / PS4Controller.MAX_JOY_VAL
    def on_R3_x_at_rest(self):
    #     """R3 joystick is at rest after the joystick was moved and let go off"""
        self.RightJoystickX=0

    # #RightThumb
    def on_R3_press(self):
    #     """R3 joystick is clicked. This event is only detected when connecting without ds4drv"""
        self.RightThumb=1
    def on_R3_release(self):
    #     """R3 joystick is released after the click. This event is only detected when connecting without ds4drv"""
        self.RightThumb=0

    # # Start
    def on_options_press(self):
        self.Start=1
    def on_options_release(self):
        self.Start=0

    # # Back
    def on_share_press(self):
    #     """this event is only detected when connecting without ds4drv"""
        self.Back=1
    def on_share_release(self):
    #     """this event is only detected when connecting without ds4drv"""
        self.Back=0

    # # # Home
    # def on_playstation_button_press(self):
    # #     """this event is only detected when connecting without ds4drv"""
    #     self.X=1
    # def on_playstation_button_release(self):
    # #     """this event is only detected when connecting without ds4drv"""
        # self.X=0
    def _monitor_controller(self):
        self.listen()