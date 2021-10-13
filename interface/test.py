
from pyPS4Controller.controller import Controller
from pyPS4Controller.event_mapping.DefaultMapping import DefaultMapping
import threading
from pdb import set_trace as trace


class PS4Controller(Controller):

    def __init__(self, **kwargs):
        Controller.__init__(self, **kwargs)
        self.X=0

        self._monitor_thread = threading.Thread(target=self._monitor_controller, args=())
        self._monitor_thread.daemon = True
        self._monitor_thread.start()
    def read(self):
        x=self.X
        return [0,0,0,
        0,0,0,
        0,0,
        0,0,
        0,0,0,0,
        x,0,0,0,
        0,0]
    def on_x_press(self):
        self.X=1
        # trace()
    def on_x_release(self):
        self.X=0
    def _monitor_controller(self):
        self.listen()