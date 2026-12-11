import geopandas as gpd
from SETTINGS import *

def flatten(ls):
    return [i for l in ls for i in l]

def flatten_unique(lst):
    return list(set().union(*lst))

def list_to_gdf(l, CRS_=CRS_):
    return gpd.GeoDataFrame({'geometry':l,
                            'id':list(range(len(l)))}, crs=CRS_)

def gpd_concat(dfa,dfb):
    import warnings
    warnings.simplefilter("ignore", UserWarning)
    return gpd.GeoDataFrame(pd.concat([dfa,dfb]), crs=dfa.crs)
    
def raster_to_gdf(path, filename):
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio

    with rasterio.open(path+filename) as src:
        data = src.read(1)
        rows, cols = np.where(data >= 0)
        crs_ = src.read_crs()

        xs, ys = rasterio.transform.xy(src.transform, rows, cols)

    df = pd.DataFrame({"x": xs, "y": ys, "z": data[rows, cols]})

    gdf_points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.x, df.y),
        crs=crs_
    )
    return gdf_points

def normalize_text(text):
    import unicodedata

    # Normalize unicode (separate letters and accents)
    text = unicodedata.normalize('NFD', text)
    
    # Remove diacritics (accent marks)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    
    # Lowercase
    return text.lower()

def invert_dictionary_with_lists_as_values(d):
    inverse = {}
    for k,v in d.items():
        for x in v:
            inverse.setdefault(x, []).append(k)
    return {k:list(set(v)) for k,v in inverse.items()} 
    
def str_to_dict(string):
    import re
    #Now removing { and }
    s = string.replace("{" ,"")
    finalstring = s.replace("}" , "")
    #Splitting the string based on , we get key value pairs
    list = finalstring.split(",")

    dictionary ={}
    for i in list:
        #Get Key Value pairs separately to store in dictionary
        keyvalue = i.split(":")

        m = int(re.findall('\d+',keyvalue[0])[1])
        #Replacing the single quotes in the leading.
        dictionary[m] = int(keyvalue[1])
    return dictionary