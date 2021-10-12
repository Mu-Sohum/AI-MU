from pandas.core.frame import DataFrame
from fastai.vision.all import *
from pathlib import Path
import time
import cv2
from pdb import set_trace as trace
import numpy as np
import pandas as pd
from natsort import natsorted
import glob
# from base.grabscreen import grab_screen
class Data():
    def __init__(self, game_dir):
        self.df = pd.read_csv(game_dir/'exp.csv')

    def learn_from(self):
        # # Get all GAMEs in data directory
        print("Preparing data")
        # Define root directory
        APP_DIR=Path(__file__).parents[0]
        # Define data directory
        DATA_DIR=APP_DIR / "memory" 
        # Get all game directories
        _game='GAME_?'  
        _games=[Path(game) for game in glob.glob((DATA_DIR/_game).as_posix())]
        # Create initial game dataframe
        # # Load data for each game
        GAMES=[]
        for game in _games:
            data=Data(game)
            GAMES.append(data.df)
        df = pd.concat(GAMES, axis=0, ignore_index=True)
        # trace()
        print('Creating DataLoaders...')
        dls = ImageDataLoaders.from_df(df, path=DATA_DIR, bs=40, num_workers=0, label_col=1, label_delim=" ")
        # trace()
        print('DataLoaders created.')

        print('Loading resnet18...')
        learn = cnn_learner(dls, resnet18, metrics=error_rate)

        # trace()
        print("resnet18 loaded.")
        print('Type cont to train model (this will take some time): ')

        
        learn.fine_tune(4, base_lr=1.0e-02)
        print('Training complete.')

        # learn.save(DATA_DIR)
        EXPORT=DATA_DIR/"trained"
        EXPORT.mkdir(parents=True,exist_ok=True)
        mu0=input('?.pkl: ')
        print('Exporting model...')
        learn.export(EXPORT/mu0)
        print('Done.')


if __name__ == '__main__':
    self.learn_from()