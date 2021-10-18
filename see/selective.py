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
        """Init"""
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
        self.length=None
        self.parent=None
    
    def reset_memory(self):
        """Reinitialise (called before saving Element as pickle)."""
        self.input_image=None
        self.fromCenter=False
        self.images = []
        self.values=[]
        self.image_files=[]
        self.bw_image=None
        self.abstraction=Abstraction()

    def get_element_abstractions(self):
        """Get some useful information through abstracting attributes of the image."""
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
        """Save screen grabs of selected region and saves the image in short-term memory."""
        image = self.see_region()
        self.images.append(image)
    
    def commit_element_images_to_memory(self):
        """Called at the end of a recording session. 
        Commits images in short-term memory (RAM) to long-term memory (disk).
        Also performs some image transformation depending on Element type."""
        for idx, image in enumerate(self.images):
            image_file=self.element_dir/f'{self.name}_image_{idx}.png'
            info(f'Image: {image_file}')
            if self.type=='progress_bar':
                self.process_progress_bar(image, image_file)
            elif self.type == 'score':
                self.process_score(image, image_file)
            else:
                self.image_files.append(image_file)
                cv2.imwrite(image_file.as_posix(), image)
        print(f'Values: {self.values}')

    def process_progress_bar(self, image, image_file):
        """Process a progress bar in order to derive its current "fullness value"
        """
        self.abstraction.image=image
        self.abstraction.dominant=self.dominant
        self.abstraction.reference_max_bw=self.reference_max_bw
        self.abstraction.bw_image=self.abstraction.abstract_binary_image_dominant()
        value=self.abstraction.abstract_binary_ratio()
        self.values.append(value)
        self.image_files.append(str(image_file))
        cv2.imwrite(image_file.as_posix(), self.abstraction.bw_image)
    
    def process_score(self, image, image_file):
        """Process a sectioned grid of score values in order to derive score.
        """
        self.abstraction.image=image
        self.abstraction.dominant=self.dominant
        self.abstraction.bw_image=self.abstraction.abstract_binary_image_dominant(k='score')
        self.image_files.append(str(image_file))
        img=self.abstraction.bw_image
        constant= cv2.copyMakeBorder(img,0,0,7,7,cv2.BORDER_CONSTANT,value=[0,0,0]) #~[40,40] square for souls
        img = cv2.resize(constant,(28,28),interpolation=cv2.INTER_LINEAR_EXACT) # 'cause we're using MNIST, we want the images to be [28,28]
        cv2.imwrite(image_file.as_posix(), img)
        count_black=np.sum(img == [0,0,0])
        print(f'Count black {count_black}')
        print(f'Max count_black: 2352')
        if not count_black >= 2290 and count_black <= 2352: 
            image = cv2.imread(image_file.as_posix())
            value=self.abstraction.abstract_digit(image=image)
            self.values.append(value)
        else:
            self.values.append('')

    def commit_element_reference_images_to_memory(self):
        """Commit reference images (of intital screengrab) to long-term memory.
            Note: If you're creating a progress_bar element, make sure that you select the bar,
            when it is full."""
        # Define and create the full color reference image.
        color=self.element_dir/f'{self.name}_reference_image_color.png'
        info(f'Creating {color}')
        cv2.imwrite(color.as_posix(), self.reference_image_color)
        # Define and create the black and white transformed image
        bw=self.element_dir/f'{self.name}_reference_image_bw.png'
        info(f'Creating {bw}')
        cv2.imwrite(bw.as_posix(), self.reference_image_bw)

    def see_region(self):
        """Take screen-grab of selected region"""
        return self.sight.watch_this_region(region=self.region)

    def pay_attention_to_region(self):
        """Create a new Element object"""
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
        """Creates a new Element object for each selected region, 
        and assigns that object as an attribute of self"""
        self.length=len(self.regions)
        for idx, region in enumerate(self.regions):
            _element=Element()
            _element.length=self.length
            _element.name=f'{self.name}_{idx}'
            _element.parent=self.name
            _element.type=self.type
            _element.element_dir=self.element_dir/f'{_element.name}'
            _element.element_dir.mkdir(parents=True,exist_ok=True)
            _element.region=region
            _element.complexity=self.complexity
            _element.length=self.length
            _element.get_element_abstractions()
            setattr(self,f'{_element.name}',_element)
            self.elements.append(_element.name)

    def pay_attention_to_cluster(self):
        """Create a new ElementCluster object, 
        where each element is a (non-uniform) segment of the region selected.
        """
        # (each time the Select Multi button is clicked, a new cluster object is created)
        self.regions = cv2.selectROIs(self.name, self.input_image, self.fromCenter)
        if not (0,0,0,0) in self.regions:
            print(f'Elements in cluster: {self.length}')
            self.max_height = max(self.regions,key=itemgetter(1))[3]
            print(f'Image selection cluster max height: {self.max_height}')
            self.complexity='multi'
            self.build_cluster()
        cv2.destroyAllWindows()

    def pay_attention_to_cluster_grid(self,n=4):
        """Create a new ElementCluster object, 
        where each element is a uniform segment of the region selected.
        """
        # (each time the Select Region button is clicked, a new region object is created)
        region = cv2.selectROI(self.name, self.input_image, self.fromCenter)
        self.regions=[]
        if not region==(0,0,0,0):
            self.complexity='multi'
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

