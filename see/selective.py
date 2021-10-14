import cv2
import logging
from logging import info
from operator import itemgetter
import numpy as np
from pathlib import Path
from see.vision import Sight
from understand.abstract import Abstraction
from pdb import set_trace as trace
import pickle

class Element(object):
    def __init__(self):
        self.name=''
        self.element_dir=None
        self.input_image=None
        self.fromCenter=False
        self.images = []
        self.values=[]
        self.image_files=[]
        self.bw_image=None
        self.abstraction=Abstraction()
        self.sight=Sight()
        self.type=None
    
    def reset_memory(self):
        self.input_image=None
        self.fromCenter=False
        self.images = []
        self.values=[]
        self.image_files=[]
        self.bw_image=None
        self.abstraction=Abstraction()

    def get_element_abstractions(self):
        print(f'Region selected: {self.region}')
        self.reference_image_color = self.see_region()
        self.abstraction.image=self.reference_image_color
        self.dominant = self.abstraction.abstract_dominant_colors()
        print(f'Dominant color: {self.dominant}')
        self.reference_image_bw = self.abstraction.abstract_binary_image_dominant()
        self.average_color = self.abstraction.abstract_average_color()
        print(f'Average color: {self.average_color}')
        self.abstraction.reference_image_bw = self.reference_image_bw
        self.reference_max_bw = self.abstraction.abstract_reference_max_bw()
        print(f'Count of white pixels in reference image: {self.reference_max_bw}')
        print('Done. Showing image:')
        
    def remember_element_images(self):
        image = self.see_region()
        self.images.append(image)
    
    def commit_element_images_to_memory(self):
        for idx, image in enumerate(self.images):
            image_file=self.element_dir/f'{self.name}_image_{idx}.png'
            info(f'Image: {image_file}')
            if self.type=='progress_bar':
                self.abstraction.image=image
                self.abstraction.dominant=self.dominant
                self.abstraction.reference_max_bw=self.reference_max_bw
                self.abstraction.bw_image=self.abstraction.abstract_binary_image_dominant()
                value=self.abstraction.abstract_binary_ratio()
                self.values.append(value)
                self.image_files.append(str(image_file))
                cv2.imwrite(image_file.as_posix(), self.abstraction.bw_image)
            else:
                self.image_files.append(image_file)
                cv2.imwrite(image_file.as_posix(), image)

    def commit_element_reference_images_to_memory(self):
        # Define and create the full color reference image.
        color=self.element_dir/f'{self.name}_reference_image_color.png'
        info(f'Creating {color}')
        cv2.imwrite(color.as_posix(), self.reference_image_color)
        # Define and create the black and white transformed image
        bw=self.element_dir/f'{self.name}_reference_image_bw.png'
        info(f'Creating {bw}')
        cv2.imwrite(bw.as_posix(), self.reference_image_bw)

    def see_region(self):
        return self.sight.watch_this_region(region=self.region)

    def pay_attention_to_region(self):
        # (each time the Select Region button is clicked, a new region object is created)
        self.region = cv2.selectROI(self.name, self.input_image, self.fromCenter)
        if not self.region==(0,0,0,0):
            self.complexity='single'
            info(f'Region selected: {self.region}')
            cv2.destroyAllWindows()
            self.get_element_abstractions()


class ElementCluster(Element):
    def __init__(self):
        self.name=''
        self.max_height=0
        self.elements=[]
        self.fromCenter=False

    def build_cluster(self):
        for idx, region in enumerate(self.regions):
            _element=Element()
            _element.name=f'{self.name}_{idx}'
            _element.element_dir=self.element_dir/f'{_element.name}'
            _element.element_dir.mkdir(parents=True,exist_ok=True)
            _element.region=region
            _element.complexity='multi'
            _element.get_element_abstractions()
            setattr(self,f'{_element.name}',_element)
            self.elements.append(_element.name)

    def pay_attention_to_cluster(self):
        # (each time the Select Multi button is clicked, a new cluster object is created)
        self.regions = cv2.selectROIs(self.name, self.input_image, self.fromCenter)
        if not (0,0,0,0) in self.regions:
            self.length=len(self.regions)
            print(f'Elements in cluster: {self.length}')
            self.max_height = max(self.regions,key=itemgetter(1))[3]
            print(f'Image selection cluster max height: {self.max_height}')
            self.complexity='multi'
            self.build_cluster()
        cv2.destroyAllWindows()

    def pay_attention_to_cluster_grid(self,n=4):
        # (each time the Select Region button is clicked, a new region object is created)
        region = cv2.selectROI(self.name, self.input_image, self.fromCenter)
        self.regions=[]
        if not region==(0,0,0,0):
            self.complexity='single'
            region_width=region[2]//n
            for i in range(n):
                region_segment=[0,0,0,0]
                region_segment[0]=region[0]+i*region_width 
                region_segment[1]=region[1]
                region_segment[2]=region_width
                region_segment[3]=region[3]
                self.regions.append(tuple(region_segment))
            self.build_cluster()

        cv2.destroyAllWindows()

