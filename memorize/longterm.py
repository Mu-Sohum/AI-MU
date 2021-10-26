from os import name
from pdb import set_trace as trace
import cv2
import numpy as np
import pandas as pd
from pandas import DataFrame as DF
import logging
from logging import info
from see.selective import ElementCluster, Element
from understand.abstract import Abstraction
import pickle
from collections import deque
class Memory():

    def __init__(self, directory):
        self.GAME_DIR=directory.GAME_DIR
        self.GAME=directory.GAME
        self.MEMORY_DIR=directory.MEMORY_DIR
        self.data_csv=None
        self.actions=[]
        self.images=[]
        self.concretization=None
        self.abstraction=Abstraction()
    
    
    def commit_actions_to_memory(self):
        """ Commits action data to long term memory.
        input: list -> self.actions from self.short_term_memory
        output: .csv -> creates a new csv with data from self.actions
        data.csv is a raw array of lists taking the form: image_file,col_a,col_b,...
        where the columns are the values for hardware inputs. 
        """
        with open(self.data_csv, 'w') as writer:
            for line in self.actions:
                writer.write(line)
                writer.write("\n")


    def commit_images_to_memory(self):
        """Commits image data to long term memory.
        input: list -> self.actions from self.short_term_memory
        output: image_id.jpg for every frame, where id is the frame iterator.
        """

        self.load_elements()
        image_files = np.loadtxt(self.data_csv, delimiter=',', dtype=str, usecols=(0,))
        print('Saving images to longterm memory.....')
        for idx, image_file in enumerate(image_files):
            print(f'Image {idx}')
            try:
                image = cv2.cvtColor(self.images[idx], cv2.COLOR_BGRA2RGB)
            except:
                trace()
            if (not image_file == f"{self.GAME}/img_-1.jpg") and (not image_file == f"{self.GAME}/img_0.jpg"):
                _image_file=self.GAME_DIR.parents[0]/image_file
                info(f'Image: {_image_file}')
                self.abstraction.image=image
                edged = self.abstraction.abstract_edges()
                cv2.imwrite(_image_file.as_posix(), edged)
                for element in self.selected_elements:
                    _element = getattr(self, element)
                    print(f'Started {_element.name}. Type: {_element.type}')
                    left=_element.region[0]
                    top=_element.region[1]
                    x=_element.region[2]
                    y=_element.region[3]
                    img = image[top:top+y,left:left+x]
                    _element.abstraction.image = img
                    _element.images.append(img)
                    print(f'Finished {_element.name}')
            else:
                pass
    
    def commit_elements_to_memory(self):
        print('Starting...')
        for element in self.selected_elements:
            _element=getattr(self,element)
            print(f'Started {_element.name}. Type: {_element.type}')
            print(f'Element images length: {len(_element.images)}')
            _element.commit_element_images_to_memory()
            self.concretization.concretize_element(_element)
            print('Done.')

        print('Finished.')
    
    def load_elements(self):
        """
        Load an element from a pickle file and assign their attributes to a new Element object
        """
        print('Loading elements...')
        try:
            from interface.load import Load
            load=Load(self.MEMORY_DIR/'elements')
            for element in load.selected_elements:
                print(f'Loading {element}')
                data = load.DIR/f'{element}.pickle'
                with open(data,'rb') as pickled_element:
                    obj = (pickle.load(pickled_element))
                    obj.element_dir=self.GAME_DIR/'elements'/obj.name
                    obj.element_dir.mkdir(parents=True,exist_ok=True) 
                    setattr(self, element, obj)
            self.selected_elements = load.selected_elements
        except FileNotFoundError as error:
            print(f'{error}. Did you forget to save?')


