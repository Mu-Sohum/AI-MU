# External
from pdb import set_trace as trace
from logging import info
import queue
from cv2 import imshow as show
import dearpygui.dearpygui as gui
from .configure import GameDirectory
# from devices import XboxController as Controller
import cv2
import numpy as np
import time
from time import time
import pickle
# Internal
from see.vision import Sight
from see.selective import Element, ElementCluster
import memorize.shortterm as short_term
import memorize.longterm as long_term
import understand.abstract as abstract
from understand.process import Concretization
from .devices.ps4 import PS4Controller
from multiprocessing import Process, Queue
import mss


class UI():
    def __init__(self):
        self.directory=GameDirectory()
        info(f'App directory: {self.directory.APP_ROOT}')
        # self.controller=Controller()
        self.controller = PS4Controller(interface="/dev/input/js0", connecting_using_ds4drv=False)
        self.VIEW = False
        self.RECORDING = False
        self.viewport = gui.create_viewport(title='AI-MU', width=800, height=600)

        self.sight=Sight()
        self.abstraction=abstract.Abstraction()
        self.q=Queue()
        self.acquire=Process(target=self.grab, args=(self.q,1500))
        self.remember=Process(target=self.save, args=(self.q,))

        self.short_term_memory=short_term.Memory()
        self.short_term_memory.GAME=self.directory.GAME
        self.short_term_memory.GAME_DIR=self.directory.GAME_DIR

        self.long_term_memory=long_term.Memory()
        self.long_term_memory.GAME=self.directory.GAME
        self.long_term_memory.GAME_DIR=self.directory.GAME_DIR
        self.long_term_memory.data_csv=self.directory.GAME_DIR/'data.csv'

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.pickle = self.directory.MEMORY_DIR/'elements'/'main.pickle'
        self.available_types=["progress_bar", "score"]
        try:
            print('Looking for saved elements...')
            self.load_elements()
        except FileNotFoundError as error:
            print(f'{error} - No {self.pickle} found. Starting fresh...')
            pass

        self.main_window()

    def __reinit__(self):
        self.directory=GameDirectory()
        info(f'App directory: {self.directory.APP_ROOT}')
        # self.controller=Controller()
        self.VIEW = False
        self.RECORDING = False

        self.sight=Sight()
        self.abstraction=abstract.Abstraction()
        self.q=Queue()

        self.short_term_memory=short_term.Memory()
        self.short_term_memory.GAME=self.directory.GAME
        self.short_term_memory.GAME_DIR=self.directory.GAME_DIR

        self.long_term_memory=long_term.Memory()
        self.long_term_memory.GAME=self.directory.GAME
        self.long_term_memory.GAME_DIR=self.directory.GAME_DIR
        self.long_term_memory.data_csv=self.directory.GAME_DIR/'data.csv'

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.pickle = self.directory.MEMORY_DIR/'elements'/'main.pickle'
        self.load_elements()

    def main_window(self):
        """
        Main window for the Artificial Intelligence and Machine-learning User-interface.
        Accepts no arguments. Should be run using run.py
        """
        gui.setup_dearpygui(viewport=self.viewport)
        ###/MAIN PANEL###
        with gui.window(id="master", label="Master") as master:
            #TITLE
            gui.add_text("Artificial Intelligence and Machine-learning User-interface")
            #PLOT
            gui.add_simple_plot(min_scale=-1.0, max_scale=1.0, width=400,height=300, id="input_plot")
            #ELEMENTS
            gui.add_input_text(id='element_name',hint='Element name...',width=130)
            gui.add_same_line(spacing=10)
            gui.add_input_text(id='element_type',hint='Element type...',width=130)
            gui.add_same_line(spacing=10)
            gui.add_input_text(id='element_sections',hint='Sections...',width=130)
            gui.add_button(id='select_element',label="Select Element",width=130,callback=self.select_element)
            gui.add_same_line(spacing=10)
            #CLUSTERS
            gui.add_button(id='select_element_cluster',label="Select Cluster",width=130,callback=self.select_cluster)
            gui.add_same_line(spacing=10)
            gui.add_button(id='select_element_grid',label="Select Grid",width=130,callback=self.select_grid)
            #CONFIG
            gui.add_button(id='save_elements',label="Save Elements",width=130,callback=self.save_elements)
            gui.add_same_line(spacing=10)
            gui.add_button(id='load_elements',label="Load Elements",width=130,callback=self.load_elements)
            #RECORD
            gui.add_button(id='record',label="Record",width=130,callback=self.start_recording)
            gui.add_same_line(spacing=10)
            gui.add_button(id='stop',label="Stop Recording",width=130,callback=self.stop_recording)
            #SHOW FIXME: This doesn't work on linux.
            # gui.add_button(id='show_cv',label="Show CV",width=130,callback=self.show_cv)
            # gui.add_same_line(spacing=10)
            # gui.add_button(id='hide_cv',label="Hide CV",width=130,callback=self.stop_cv)
            #DEBUG
            gui.add_button(id='debug',label="Debug",width=130,callback=gui.show_debug)
            gui.add_same_line(spacing=10)
            #COMPUTER VISION
            gui.add_button(id='configure_cv',label="Configure CV",width=130)
        gui.show_viewport(self.viewport)
        gui.set_primary_window('master', True)
        # /Mainloop
        while gui.is_dearpygui_running():
            # self.update_input_plot_data(self.controller.read())
                # self.short_term_memory.tick=time()
                # self.short_term_memory.input_data=self.controller.read()
                # self.abstraction.image = self.short_term_memory.input_image
                # self.short_term_memory.input_image=self.abstraction.abstract_edges()
                # self.short_term_memory.remember_actions()
                # self.short_term_memory.remember_elements()
            gui.render_dearpygui_frame()
        gui.cleanup_dearpygui()

    def grab(self,queue,timer):
        """Take a screenshot of the defined screen.
            input: dict, region ("top":off_x, "left":y_off, "width":x, "height":y) OR none 
            
            By default, region draws a 1080p rectangle from the top left corner
            of your main display.

            returns cv2 cvtColor(Blue Green Red Alpha to Reg Green Blue) image
        """
        with mss.mss() as sct:
            self.mon=sct.monitors[1]
            self.monitor={"top": self.mon['top'], "left": self.mon['left'], "width": 1920, "height": 1080}
            for i in range(timer):
                queue.put(sct.grab(self.monitor))
                print(i)
        queue.put(None)
        print('Done.')

    def save(self,queue):
        while "there are images to process":
            self.short_term_memory.input_image=queue.get()
            if self.short_term_memory.input_image is None:
                break
            cv2.imshow('image',np.array(self.short_term_memory.input_image))
            print(self.short_term_memory.t)
            self.short_term_memory.t+=1

    # Computer Vision
    def show_cv(self):
        print('VIEWING Computer Vision...')
        cv2.imshow('Computer Vision', self.short_term_memory.input_image)
        print('Press Q and click Hide to exit')
        if cv2.waitKey(1) & 0xFF == ord('q'):
            pass
    def stop_cv(self):
        try:
            cv2.destroyWindow('Computer Vision')
        except:
            pass
        print('STOPPED VIEW.')
        self.VIEW=False

    # Recording
    def start_recording(self):
        print('RECORDING...')
        self.acquire.start()

    def stop_recording(self):
        info('Committing to memory...')
        self.remember.start()
        # self.commit_to_memory()

    def commit_to_memory(self):
        """Take all short term memory objects and convert them to their long-term forms
        inputs: images lists, action data, element data (associated values and images)
        outputs: several csv's including the main experience.csv which is used to train the agent.
        """
        self.concretization.timestamps=self.short_term_memory.timestamps
        self.long_term_memory.actions=self.short_term_memory.action_data
        self.long_term_memory.commit_actions_to_memory()

        self.long_term_memory.images=self.short_term_memory.images
        self.long_term_memory.commit_images_to_memory()
        self.concretization.concretize_actions()
        self.concretization.concretize_temporal_frame()
        self.concretization.selected_elements=self.short_term_memory.selected_elements
        self.digit_classifier=self.abstraction.load_digit_classifier()
        for element in self.short_term_memory.selected_elements:
            _element=getattr(self.short_term_memory,f'{element}')
            _element.abstraction.digit_classifier=self.digit_classifier
            self.long_term_memory.commit_element_to_memory(_element)
            self.concretization.concretize_element(_element)
        self.concretization.concretize_experience()
        print('Reinitialising....')
        self.__reinit__()


# Functions
    def update_input_plot_data(self,input_plot_data=[]):
        """Translates the data stream from the controller into an updating plot"""
        if len(input_plot_data) > 100:
            input_plot_data.pop(0)
        gui.set_value("input_plot", input_plot_data)
        input_plot_data.append(self.controller.read())


    def select_element(self):
        """Select an element on the screen and get the attributes of the image data for that region.
            Creates a new Element object."""
        element = Element()
        element.input_image=self.sight.watch_this_screen()
        element.name=gui.get_value('element_name')
        element.type=gui.get_value('element_type')
        print(f'Available Types:{self.available_types}')
        if element.name != '':
            element.element_dir=self.short_term_memory.GAME_DIR/'elements'/element.name
            element.element_dir.mkdir(parents=True,exist_ok=True)
            element.pay_attention_to_region()
            setattr(self.short_term_memory,element.name,element)
            self.short_term_memory.selected_elements.append(element.name)
            if element.region != (0,0,0,0):
                while True:
                    cv2.imshow(element.name, element.reference_image_color)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        cv2.destroyWindow(element.name)
                        break
            else:
                pass
        else:
            print('Please enter a name for your element.')

    def select_cluster(self):
        cluster = ElementCluster()
        cluster.input_image=self.sight.watch_this_screen()
        cluster.name=gui.get_value('element_name')
        cluster.type=gui.get_value('element_type')
        print(f'Available Types:{self.available_types}')
        if cluster.name != '':
            cluster.element_dir=self.short_term_memory.GAME_DIR/'elements'/cluster.name
            cluster.element_dir.mkdir(parents=True,exist_ok=True)
            print('SELECTION MULTI: Press "Esc" when done.')
            cluster.pay_attention_to_cluster()
            for element in cluster.elements:
                self.short_term_memory.selected_elements.append(element)
                _element=getattr(cluster,element)
                setattr(self.short_term_memory, element, _element)
        else:
            print('Please enter a name for your element.')

    def select_grid(self):
        cluster = ElementCluster()
        cluster.input_image=self.sight.watch_this_screen()
        cluster.name=gui.get_value('element_name')
        n=int(gui.get_value('element_sections'))
        cluster.type=gui.get_value('element_type')
        print(f'Available Types:{self.available_types}')
        if cluster.name != '':
            cluster.element_dir=self.short_term_memory.GAME_DIR/'elements'/cluster.name
            cluster.element_dir.mkdir(parents=True,exist_ok=True)
            if n >=2:
                cluster.pay_attention_to_cluster_grid(n)
            else:
                cluster.pay_attention_to_cluster_grid
            for element in cluster.elements:
                self.short_term_memory.selected_elements.append(element)
                _element=getattr(cluster,element)
                setattr(self.short_term_memory, element, _element)
        else:
            print('Please enter a name for your element.')


    def save_elements(self):
        """Export selected elements list as main.pickle"""
        if self.short_term_memory.selected_elements != []:
            print(f'Saving selected elements as {self.pickle}')
            print(f'Selected elements: {self.short_term_memory.selected_elements}')
            with open(self.pickle, 'wb') as pickled_element_list:
                pickle.dump(self.short_term_memory.selected_elements,
                pickled_element_list,
                protocol=pickle.HIGHEST_PROTOCOL)
        else:
            print('Selected Elements list is empty.')
    #TODO: Implement a cleaner method of adding and removing items from the list
    def load_elements(self):
        """
        Load an element from a pickle file and assign their attributes to a new Element object
        """
        print('Loading elements...')
        try:
            from .load import Load
            load=Load(self.directory.MEMORY_DIR/'elements')
            for element in load.selected_elements:
                print(f'Loading {element}')
                data = load.DIR/f'{element}.pickle'
                with open(data,'rb') as pickled_element:
                    obj = (pickle.load(pickled_element))
                    obj.element_dir=self.short_term_memory.GAME_DIR/'elements'/obj.name
                    obj.element_dir.mkdir(parents=True,exist_ok=True) 
                    setattr(self.short_term_memory, element, obj)
            self.short_term_memory.selected_elements = load.selected_elements
        except FileNotFoundError as error:
            print(f'{error}. Did you forget to save?')
