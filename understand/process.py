from pathlib import Path
import pandas as pd
from pandas import DataFrame as DF
from logging import info
import logging
import cv2
from see.selective import Element
from understand.abstract import Abstraction
from pdb import set_trace as trace
import pickle
import numpy as np
class Concretization():
    """Concretizatize raw information.
    input: data.csv and all images associated.
    output: x,y,z.csv, reference images
    """
    def __init__(self):
        self.GAME_DIR=Path()
        self.timestamps=[]
        self.selected_elements=[]
        self.score=[]
        self.scores=[]
        self.score_length=None


    def concretize_actions(self):
        """Add headers and abstract temporal frame from data.csv input data.
        input: data.csv
        output: named_inputs.csv
        """

        header=["ImageFile", #COL0
        "LeftJoyX", "LeftJoyY", "LeftThumb",
        "RightJoyX", 'RightJoyY', "RightThumb",
        "LeftBumper", "LeftTrigger",
        "RightBumper", "RightTrigger",
        "Up", "Down", "Left", "Right",
        "ButtonWest", "ButtonNorth", "ButtonSouth", "ButtonEast",
        "Start", "Back"]#COL 18,19

        self.data_csv=self.GAME_DIR/'data.csv'
        self.named=self.GAME_DIR/'named_inputs.csv'
        self.percieved=self.GAME_DIR/'human_readable_percieved.csv'
        print('Adding headers to data.csv....')
        data = pd.read_csv(self.data_csv)
        self.df_named=data.set_axis(header,axis=1,inplace=False)

        print(f'Creating human readable {self.percieved}.....')
        self.df_named.to_csv(self.percieved, index=True)
    

    def concretize_temporal_frame(self):
        """Apply a rolling inverse triangulation to all input values.
           This creates a temporal frame through abstraction.
           A window input is selected on each instance of a binary input's value being 1.
           The preceding n frames will then have their values modified to increase the weight
           of that action BEFORE the event prompting that actions occurs.
           This is based on human reaction time.
           The AI needs to understand that the frames preceding an event are what trigger the event,
           not the frames during or after the event."""
        self.temporal=self.GAME_DIR/'human_readable_temporal_frame.csv'
        temporal_frame = Abstraction()
        temporal_frame.df = self.df_named
        self.df_temporal=temporal_frame.abstract_temporal_frame()
        print(f'Creating human readable {self.temporal}.....')
        self.df_temporal.to_csv(self.temporal, index=False)


    def concretize_element(self, element:Element):
        """Create the csv's (of values) for every observed element.
        input: element: Element object from short_term_memory
        output: element.name directory with images of that element for each frame.
                element.csv, timestamped dataframe with a single column of the abstracted values
                             of the corresponding image. 
        """
        if element.complexity=='single' and element.type=='progress_bar':
            print(f'Processing {element.name}...')
            if element.values != []:
                output = element.element_dir/f'{element.name}.csv'
                element_to_append = DF(element.values, columns=[f'{element.name}'])
                element_to_append.to_csv(output, index=False)
                setattr(self, element.name,element_to_append)
            else:
                pass
        elif element.complexity=='multi' and element.type=='score':
            print(f'Processing {element.name}')
            # print(f'Element parent: {element.parent}')
            if element.values != []:
                output = element.element_dir/f'{element.name}.csv'
                self.score_length=element.length
                self.score.append(element.values)
            else:
                pass
        else:
            print('Cluster element')
        ELEMENTS_DIR=self.GAME_DIR.parents[1]/'elements'
        ELEMENTS_DIR.mkdir(parents=True,exist_ok=True)
        pickled=ELEMENTS_DIR/f'{element.name}.pickle'
        with open(pickled, 'wb') as pickled_element:
            element.reset_memory()
            pickle.dump(element,pickled_element,protocol=pickle.HIGHEST_PROTOCOL)
        print('Done')

        
    def concretize_experience(self):
        """Convert raw data into label vectors
        input: self.df_temporal (dataframe), 
               self.df_element where element is an element from the list of selected elements.
        output: experience.csv, used to train the agent.
        """
        self.exp=self.GAME_DIR/'experience.csv'
        scores_list=np.array(self.score)
        rows,cols=scores_list.shape
        scores_array=[scores_list.T[i] for i in range(cols)]
        for array in scores_array:
            _array=array.tolist()
            score_str=''.join(map(str,_array))
            try:
                score_int=int(score_str)
                self.scores.append(score_int)
            except ValueError:
                pass
        scores_df = DF(self.scores,columns=['score'])
        scores_df.to_csv(self.GAME_DIR/'score.csv', index=False)
        for element in self.selected_elements:
            try:
                df = getattr(self, element)            
                print(f'Merging into {self.temporal}...')
                _data = df[f'{element}']
                self.df_temporal = self.df_temporal.join(_data)
            except AttributeError as error:
                print(f'{element} has no values to merge. Hence, {error}')
                pass
        try:
            self.df_temporal=self.df_temporal.join(scores_df)
        except AttributeError as error:
            print(f'{element} has no values to merge. Hence, {error}')
            pass
        
        self.df_temporal.to_csv(self.GAME_DIR/f'human_readable_ammended.csv', index=False)
        print(f'Creating {self.exp}...')
        self.df_experience=self.df_temporal
        self.df_experience['Values']=self.df_experience[
            self.df_experience.columns[1:]
            ].apply(
            lambda x: ' '.join(x.fillna(0).astype(str)),axis=1
            )
        df_experience=self.df_experience.filter(['ImageFile','Values'])
        df_experience.to_csv(self.exp, index=False)
        print('Done.')