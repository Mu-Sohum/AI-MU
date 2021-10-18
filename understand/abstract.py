from os import SEEK_CUR
import cv2
import numpy as np
import pandas
from pandas import DataFrame as DF
import logging
from logging import info
from pdb import set_trace as trace
from pathlib import Path
from fastai.vision.all import *
from fastai.data.core import *
class Abstraction():
    """Take in visual data and abstract its constituent attributes.
    Takes no arguments.
    Accepts self.images as np arrays
    """
    def __init__(self):
        self.image=None
        self.df=DF()
        self.temporal_frame=DF()
        self.digit_classifier=self.load_digit_classifier()

    def abstract_dominant_colors(self, n_colors=3,n_return=1):
        """Abstract the dominant color in an image
            Note: This assumes self.image is already defined.
            
            inputs: int, n_colors the number of colours to choose from.
                   Higher = More specific, Lower = More general.

                   int, n_return the number of "dominant" colors to return.
                   If n_return <= 1, only the most dominant color will be returned, 
                   derived using a count of pixels of that color.

            returns: list: self.dominant, [x,y,z] for the pixel values of the dominant color in the image."""
        
        # This ensures that you're not trying to return more colors than you selected.
        if n_return > n_colors:
            n_return = n_colors
        pixels = np.float32(self.image.reshape(-1, 3))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, .1)
        flags = cv2.KMEANS_RANDOM_CENTERS

        _, labels, self.palette = cv2.kmeans(pixels, n_colors, None, criteria, 10, flags)
        _, self.counts = np.unique(labels, return_counts=True)
        self.dominant = self.palette[np.argmax(self.counts)]
        info(f'dominant pixel values: {self.dominant}')
        if n_return > 1:
            return self.palette
        elif n_return == 1:
            return self.dominant
    
    def abstract_average_color(self):
        """Abstract the average color in an image
            Note: This assumes self.image is defined.
            input: Nothing
            Higher = More specific, Lower = More general
            returns: list: self.abg, [x,y,z] for the pixel values of the average color in the image.
        """
        average = self.image.mean(axis=0).mean(axis=0)
        self.avg_patch = np.ones(shape=self.image.shape, dtype=np.uint8)*np.uint8(average)
        indices = np.argsort(self.counts)[::-1]   
        freqs = np.cumsum(np.hstack([[0], self.counts[indices]/float(self.counts.sum())]))
        rows = np.int_(self.image.shape[0]*freqs)
        dom_patch = np.zeros(shape=self.image.shape, dtype=np.uint8)
        for i in range(len(rows) - 1):
            dom_patch[rows[i]:rows[i + 1], :, :] += np.uint8(self.palette[indices[i]])
        info(f'Average patch: {self.avg_patch}')
        return self.avg_patch[0][0]
        # return avg_patch
        # plt.show(fig)

    
    def abstract_reference_max_bw(self):
        return np.sum(self.reference_image_bw == 255)


    def abstract_binary_ratio(self):
        """"Abstract the current "fullness" value of an image by comparing
            the number of white pixels in the image with that images "black/white reference max" value;
            the count of white pixels in that image when the element is "full"
            input: int: reference_max
            returns: int: value between 0 and 100 (note: this isn't always true due to lighting variance etc) 
        """
        # grayself.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        # (thresh, bwself.image) = cv2.threshold(grayself.image, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        white=np.sum(self.bw_image == 255)
        if self.reference_max_bw is not None:
            diff=self.reference_max_bw-white
            ratio = diff/self.reference_max_bw
            return (1-ratio)*100
        else:
            white=np.sum(self.bw_image == 255)
            black=np.sum(self.bw_image == 0)
            total=white+black
            return ((white/total)*100)
    

    def abstract_binary_image_dominant(self, low=18, high=18,k='normal'):
        """Convert an RBG image into a black and white image by using its dominant color
            and values within range low to high of that color.
            input: list, dominant_color [x,y,z] pixel value
            returns np array, self.bw_image
        """
        white = [255,255,255]
        offwhite = [145,145,145]
        black = [0,0,0]
        # Make mask of pixels defined by color
        color_low = [x-low for x in self.dominant]
        color_high = [x+high for x in self.dominant]
        # Rmask = np.all(self.image == color,  axis=-1)
        # Make all self.dominant pixels (within prespecified range) white AND at same time everything else black
        if k=='normal':
            self.bw_image=np.where(np.all((self.image >= color_low) & (self.image <= color_high), axis=-1, keepdims=True), white, black)
        elif k=='inverted':
            self.bw_image=np.where(np.all((self.image >= color_low) & (self.image <= color_high), axis=-1, keepdims=True), black, white)
        elif k=='score':
            # I know that the numbers in the score I want to capture are 209,209,209 (off-white). So I can do this:
            self.bw_image=np.where(np.all((self.image >= offwhite) & (self.image <= white), axis=-1, keepdims=True), white, black)
        return self.bw_image
    

    def abstract_binary_image_palette(self):
        """Convert an RBG image into a black and white image by using its dominant colors
            and values within range low to high of that color.
            input: list, array [[x,y,z],[,,,],[,,,],...] pixel values of dominant colors in color palette.
            returns np array, self.bw_image
        """
        white = [255,255,255]
        black = [0,0,0]
        # Make mask of pixels defined by color
        # Rmask = np.all(self.image == color,  axis=-1)
        # Make all pixels in self.palette white | (self.image == self.palette[1]) | (self.image == self.palette[2])
        
        self.bw_image=np.where(np.all((self.image == self.palette[0]) , axis=-1, keepdims=True), white, black)
        THIS_DIR=Path(__file__).parents[0]
        file=THIS_DIR/'bar.png'
        cv2.imwrite(file.as_posix(), self.bw_image)
        
            
        return self.bw_image


    def abstract_temporal_frame(self,w=10):
        """
        """
        actions = ["LeftBumper","RightBumper",
        "Up", "Down", "Left", "Right",
        "ButtonWest", "ButtonNorth", "ButtonSouth", "ButtonEast"]
        # Apply rolling window to "actions" columns.
        self.df[actions]=self.df[actions].where(self.df[actions]==1, np.nan).rolling(window=w,closed="left",win_type="triang",min_periods=1).sum().shift(1-w)
        # Fill NaNs and reverse the rows in the actions columns
        self.temporal_frame=self.df.fillna(0)

        return self.temporal_frame 


    def abstract_edges(self,t="auto",size=[500,500],thresh=[0,100]):
        """Abstract the edges of an image/view using cv2 canny
            inputs: string, t (default=auto) a predefined transformation setup
                    list, size (default=[500,500]) the resized dimensions of the image
                    list, thresh (default=[0,100]) when using a custom t, this becomes the threshold value of the canny
            returns: a transformed grayscale image representative of the edges in the original image.
        """

        # equalize intensity of pixels on HSV channel
        img_hsv = cv2.cvtColor(self.image, cv2.COLOR_RGB2HSV)
        # Histogram equalisation on the V-channel
        img_hsv[:, :, 2] = cv2.equalizeHist(img_hsv[:, :, 2])
        # convert self.image back from HSV to RGB
        equalized = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
        # Convert to grayscale and blur
        gray = cv2.cvtColor(equalized, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        # set canny threshold based on type
        if t=="auto":
            # Set threshold based on pixel density between two quantiles
            upper=int(np.quantile(blurred,0.8))
            lower=int(np.quantile(blurred,0.4))
            self.image = cv2.Canny(self.image, lower, upper)
        elif t=="wide":
            # Set threshold to capture edges as much as possible while reducing noise
            self.image = cv2.Canny(blurred, 10, 200)
        elif t=='tight':
            # Set threshold to capture only the strongest edges
            self.image = cv2.Canny(blurred, 225, 250)
        elif t=='custom':
            # Set threshold to capture only the strongest edges
            self.image = cv2.Canny(blurred, thresh[0], thresh[1])
        # Resize the self.image
        self.image = cv2.resize(self.image, (size))
        # return the edged self.image
        return self.image

    def load_digit_classifier(self):
        THIS_DIR=Path(__file__).parents[0]
        file='digits.pkl'
        digit_classifier_file = THIS_DIR/f'{file}'
        print(f"Loading {file}...")
        digit_classifier = load_learner(digit_classifier_file)
        return digit_classifier

    def abstract_digit(self, image):
        digit, _,_= self.digit_classifier.predict(image)
        return digit
