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
from collections import deque
# Internal
from see.vision import Sight
from see.selective import Element, ElementCluster
from multiprocessing import Process, Queue
import memorize.shortterm as short_term
import memorize.longterm as long_term
import understand.abstract as abstract
from understand.process import Concretization
from .devices.ps4 import PS4Controller
from matplotlib import pyplot as plt

class UI():
    def __init__(self):
        self.directory=GameDirectory()
        self.ELEMENTS_DIR=self.directory.GAME_DIR.parents[1]/'elements'
        self.ELEMENTS_DIR.mkdir(parents=True,exist_ok=True)
        info(f'App directory: {self.directory.APP_ROOT}')
        # self.controller=Controller()
        self.controller = PS4Controller(interface="/dev/input/js0", connecting_using_ds4drv=False)
        self.VIEW = False
        self.RECORDING = False
        self.viewport = gui.create_viewport(title='AI-MU', width=800, height=600)

        self.sight=Sight()

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.short_term_memory=short_term.Memory(self.directory)
        self.short_term_memory.input_image=self.sight.watch()

        self.long_term_memory=long_term.Memory(self.directory)
        self.long_term_memory.data_csv=self.directory.GAME_DIR/'data.csv'
        self.long_term_memory.concretization=self.concretization

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.pickle = self.directory.MEMORY_DIR/'elements'/'main.pickle'
        self.available_types=["progress_bar", "score"]
        try:
            print('Looking for saved elements...')
            self.long_term_memory.load_elements()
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

        self.concretization=Concretization()
        self.concretization.GAME_DIR=self.directory.GAME_DIR

        self.short_term_memory=short_term.Memory(self.directory)
        self.short_term_memory.input_image=self.sight.watch()

        self.long_term_memory=long_term.Memory(self.directory)
        self.long_term_memory.data_csv=self.directory.GAME_DIR/'data.csv'
        self.long_term_memory.concretization=self.concretization

        self.pickle = self.directory.MEMORY_DIR/'elements'/'main.pickle'
        self.long_term_memory.load_elements()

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
            # gui.add_simple_plot(min_scale=-1.0, max_scale=1.0, width=400,height=300, id="input_plot")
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
            gui.add_button(id='load_elements',label="Load Elements",width=130,callback=self.long_term_memory.load_elements)
            #RECORD
            gui.add_button(id='record',label="Record",width=270,callback=self.start_recording)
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
            try:
                while self.RECORDING == True:
                    self.short_term_memory.t+=1
                    result,encimg=cv2.imencode('.jpg',self.sight.watch(),self.sight.encode_param)
                    self.short_term_memory.images.append(encimg)
                    self.short_term_memory.input_data=self.controller.read()
                    self.short_term_memory.remember_actions()
            except KeyboardInterrupt:
                self.stop_recording()
                pass

            gui.render_dearpygui_frame()
        gui.cleanup_dearpygui()

    # Recording
    def start_recording(self):
        print('RECORDING...')
        print('Use Ctrl+C to stop recording and save data.')
        self.RECORDING=True

    def stop_recording(self):
        print('STOPPED RECORDING.')
        self.RECORDING=False
        self.commit_to_memory()

    def commit_to_memory(self):
        """Take all short term memory objects and convert them to their long-term forms
        inputs: images lists, action data, element data (associated values and images)
        outputs: several csv's including the main experience.csv which is used to train the agent.
        """
        self.long_term_memory.actions=self.short_term_memory.action_data
        self.long_term_memory.commit_actions_to_memory()

        self.long_term_memory.images=self.short_term_memory.images
        self.long_term_memory.commit_images_to_memory()

        self.concretization.selected_elements=self.long_term_memory.selected_elements
        self.long_term_memory.concretization=self.concretization

        self.long_term_memory.concretization.concretize_actions()
        self.long_term_memory.concretization.concretize_temporal_frame()
        print("Processing elements. This will take some time...")
        self.long_term_memory.commit_elements_to_memory()
        print('Concretizing experience.')
        self.long_term_memory.concretization.concretize_experience()
        print('Reinitialising....')
        self.__reinit__()


# Functions
    # def update_input_plot_data(self,input_plot_data=[]):
    #     """Translates the data stream from the controller into an updating plot"""
    #     if len(input_plot_data) > 100:
    #         input_plot_data.pop(0)
    #     gui.set_value("input_plot", input_plot_data)
    #     input_plot_data.append(self.controller.read())


    def select_element(self):
        """Select an element on the screen and get the attributes of the image data for that region.
            Creates a new Element object."""
        element = Element()
        element.input_image=self.sight.watch()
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
                        element.commit_element_reference_images_to_memory()
                        pickled=self.ELEMENTS_DIR/f'{element.name}.pickle'
                        with open(pickled, 'wb') as pickled_element:
                            pickle.dump(element,pickled_element,protocol=pickle.HIGHEST_PROTOCOL)
                        print('Done')
                        break
            else:
                pass
        else:
            print('Please enter a name for your element.')

    def select_cluster(self):
        cluster = ElementCluster()
        cluster.input_image=self.sight.watch()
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
                _element.commit_element_reference_images_to_memory()
                pickled=self.ELEMENTS_DIR/f'{element}.pickle'
                with open(pickled, 'wb') as pickled_element:
                    pickle.dump(_element,pickled_element,protocol=pickle.HIGHEST_PROTOCOL)
                print('Done')
        else:
            print('Please enter a name for your element.')

    def select_grid(self):
        cluster = ElementCluster()
        cluster.input_image=self.sight.watch()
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
                _element.commit_element_reference_images_to_memory()
                pickled=self.ELEMENTS_DIR/f'{element}.pickle'
                with open(pickled, 'wb') as pickled_element:
                    pickle.dump(_element,pickled_element,protocol=pickle.HIGHEST_PROTOCOL)
                print('Done')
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
