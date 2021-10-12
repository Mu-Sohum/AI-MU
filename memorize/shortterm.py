# from look.see import Sight
import numpy as np
import logging
from logging import info
import cv2
from time import time

class Memory():
    def __init__(self):
        self.GAME_DIR=None
        self.selected_elements=[]
        self.main_cluster=[]
        self.current_cluster=[]
        self.input_image=None
        self.images=[]
        self.GAME=0
        self.capture=False
        self.imported=False
        self.t=0
        self.timestamps=[]
        self.tick=time()
        self.input_data=[]
        self.action_data=[]
    
    def remember_elements(self):
        """
        Stores image data for a region.

        Each selected region is an attribute of self which can be accessed by 
        self.name where 'name' is the label chosen by the user, for that region, e.g. 'name':'healthbar', 'region':(88,343,233,93).
        These names are stored in self.selected_regions, along with the region parameters
        """
        for element_name in self.selected_elements:
            element = getattr(self, element_name)
            element.remember_element_images()

    def remember_element_blocks(self):
         # Get the widths of all the images in the self.main_cluster
        heights = [y.shape[0] for y in self.main_cluster]
        widths = [x.shape[1] for x in self.main_cluster]

        # Find the maximum width value
        max_width = max(widths)

        # Get their distances from the max
        width_diffs = [max_width - width for width in widths]
        padded_cluster=[]
        
        # Create a new list of padded image arrays which have equal widths
        for idx, image in enumerate(self.main_cluster):
            
            if image.shape[1] == max_width:
                padded_cluster.append(image)
            else:
                padding=np.zeros((heights[idx],width_diffs[idx],3))
                padded_image = np.append(image,padding,axis=1)
                padded_cluster.append(padded_image)
            # 
        # Concatenate the images vertically
        self.current_cluster=np.concatenate(tuple(padded_cluster), axis=0)


    def remember_screen(self):
        image = np.array(self.input_image)
        self.images.append(image)


    def remember_actions(self):
        image_file = f'img_{str(self.t)}.png'
        # write csv line
        com=','
        image_file_string = f'{self.GAME}/{image_file}'+com
        line=f'{image_file_string}'+com.join(map(str, self.input_data))
        self.action_data.append(line)
