from os import name
from pdb import set_trace as trace
import cv2
import numpy as np
import pandas as pd
from pandas import DataFrame as DF
import logging
from logging import info
from see.selective import ElementCluster, Element
class Memory():

    def __init__(self):
        self.GAME_DIR=None
        self.data_csv=None
        self.actions=[]
        self.images=[]
        self.GAME=0
    
    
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
        output: image_id.png for every frame, where id is the frame iterator.
        """
        image_files = np.loadtxt(self.data_csv, delimiter=',', dtype=str, usecols=(0,))
        print('Saving images to longterm memory.....')
        for idx, image_file in enumerate(image_files):
            if (not image_file == f"{self.GAME}/img_-1.png") and (not image_file == f"{self.GAME}/img_0.png"):
                _image_file=self.GAME_DIR.parents[0]/image_file
                info(f'Image: {_image_file}')
                cv2.imwrite(_image_file.as_posix(), self.images[idx])
            else:
                pass


    def commit_element_to_memory(self, element:Element):
        """Commit element object to memory.
        input: element 
        output: reference_image_color,bw
                element_object.pickle (for storing element properties)"""
        # Define and create the output directory
        element.get_element_abstractions()
        element.commit_element_reference_images_to_memory()
        element.commit_element_images_to_memory()
    

    def commit_element_cluster_to_memory(self, cluster:ElementCluster):
        """Commit element objects to memory.
        input: cluster of elements 
        output: reference_image_color,bw
                element_object.pickle (for storing element properties)
                for each element in the element cluster.
        """

        for idx in range(cluster.length):
           element_name = f'{cluster.name}_{idx}'
           element = getattr(cluster,element_name)
           self.commit_element_to_memory(element)


