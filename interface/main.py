# External
from pdb import set_trace as trace
from logging import info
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


class UI():
    def __init__(self):
        self.directory=GameDirectory()
        info(f'App directory: {self.directory.APP_ROOT}')
        # self.controller=Controller()
        self.controller = PS4Controller(interface="/dev/input/js0", connecting_using_ds4drv=False)
        self.VIEW = False
        self.RECORDING = False
        self.MEMORY = object
        self.viewport = gui.create_viewport(title='AI-MU', width=800, height=600)

        self.sight=Sight()
        self.abstraction=abstract.Abstraction()

        self.short_term_memory=short_term.Memory()
        self.short_term_memory.GAME=self.directory.GAME
        self.short_term_memory.GAME_DIR=self.directory.GAME_DIR
        self.short_term_memory.input_image=self.sight.watch_this_screen()

        self.long_term_memory=long_term.Memory()
        self.long_term_memory.GAME=self.directory.GAME
        self.long_term_memory.GAME_DIR=self.directory.GAME_DIR
        self.long_term_memory.data_csv=self.directory.GAME_DIR/'data.csv'

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.pickle = self.directory.MEMORY_DIR/'elements'/'main.pickle'

        self.main_window() 
    def main_window(self):
        """
        Main window for the Artificial Intelligence and Machine-learning User-interface.
        Accepts no arguments. Should be run using run.py
        """
        gui.setup_dearpygui(viewport=self.viewport)
        ###/MAIN PANEL###
        with gui.window(id="master", label="Master") as master:
            gui.add_text("Artificial Intelligence and Machine-learning User-interface")
            gui.add_simple_plot(min_scale=-1.0, max_scale=1.0, width=400,height=300, id="input_plot")
            gui.add_button(id='record',label="Record",callback=self.start_recording)
            gui.add_same_line(spacing=10)
            gui.add_button(id='stop',label="Stop Recording",callback=self.stop_recording)

            gui.add_button(id='show_cv',label="Show Computer Vision",callback=self.show_cv)
            gui.add_same_line(spacing=10)
            gui.add_button(id='hide_cv',label="Hide Computer Vision", callback=self.stop_cv)
            gui.add_same_line(spacing=10)
            gui.add_button(id='configure_cv',label="Configure Computer Vision")

            gui.add_input_text(id='region_name',hint='Element name...',width=130)
            gui.add_same_line(spacing=10)
            gui.add_button(id='select_region',label="Select Element",callback=self.select_element)

            gui.add_input_text(id='cluster_name',hint='Cluster name...',width=130)
            gui.add_same_line(spacing=10)
            gui.add_button(id='select_region_multi',label="Select Element (cluster)")

            gui.add_button(id='load_elements',label="Load Elements",callback=self.load_elements)
            gui.add_button(id='debug',label="Debug",callback=gui.show_debug)
        gui.show_viewport(self.viewport)
        gui.set_primary_window('master', True)
        # /Mainloop
        while gui.is_dearpygui_running():
            self.update_input_plot_data(self.controller.read())
            if self.RECORDING:
                self.short_term_memory.tick=time()
                self.short_term_memory.input_data=self.controller.read()
                self.short_term_memory.input_image=self.sight.watch_this_screen()
                self.abstraction.image = self.short_term_memory.input_image
                self.short_term_memory.input_image=self.abstraction.abstract_edges()
                self.short_term_memory.remember_actions()
                self.short_term_memory.remember_screen()
                self.short_term_memory.remember_elements()
                self.short_term_memory.t+=1
                self.short_term_memory.timestamps.append(self.short_term_memory.tick)
            else:
                pass
            gui.render_dearpygui_frame()
        gui.cleanup_dearpygui()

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
        self.RECORDING=True
    def stop_recording(self):
        print('STOPPED RECORDING.')
        self.RECORDING=False
        self.commit_to_memory()
        info('Committing to memory...')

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
        for element in self.short_term_memory.selected_elements:
            _element=getattr(self.short_term_memory,f'{element}')
            if _element.complexity=='single':
                self.long_term_memory.commit_element_to_memory(_element)
            else:
                self.long_term_memory.commit_element_cluster_to_memory(_element)
            self.concretization.concretize_element(_element)
        self.concretization.concretize_experience()
        with open(self.pickle, 'wb') as pickled_element_list:
            pickle.dump(self.concretization.selected_elements,
            pickled_element_list,
            protocol=pickle.HIGHEST_PROTOCOL)

# Functions
    def update_input_plot_data(self,input_plot_data=[]):
        if len(input_plot_data) > 100:
            input_plot_data.pop(0)
        gui.set_value("input_plot", input_plot_data)
        input_plot_data.append(self.controller.read())

    def select_element(self):
        element = Element()
        element.input_image=self.sight.watch_this_screen()
        element.name=gui.get_value('region_name')
        if element.name != '':
            element.element_dir=self.short_term_memory.GAME_DIR/'elements'/element.name
            element.element_dir.mkdir(parents=True,exist_ok=True)
            element.pay_attention_to_region()
            setattr(self.short_term_memory,element.name,element)
            self.short_term_memory.selected_elements.append(element.name)
            element.type='progress_bar'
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

    def load_elements(self):
        """
        3. Load an element from a pickle file and assign their attributes a new Element object
        """
        print('Loading elements...')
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
