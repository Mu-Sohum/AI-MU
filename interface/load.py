import numpy as np
import pandas as pd
import pickle
from .configure import GameDirectory as Directory

class Load():
        """Load object from pickle file
        This object contains a list of selected Elements, as well as IDE configuration specifications.
        """
        def __init__(self,DIR):
                """
                1. Acces the Load object's list of Elements
                2. Each Element represents the name of a pickle file to load
                3. Load each of these files and assign their attributes a new Element object
                """
                self.DIR=DIR
                self.pickle_file = self.DIR/'main.pickle'
                with open(self.pickle_file,'rb') as file:
                        main = pickle.load(file)
                        self.selected_elements = main