import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import Point,from_wkt
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


def flatten(ls):
    return [i for l in ls for i in l]

def list_to_gdf(l, CRS_):
    return gpd.GeoDataFrame({'geometry':l,
                            'id':list(range(len(l)))}, crs=CRS_)

def gpd_concat(dfa,dfb, crs=None):
    import warnings
    warnings.simplefilter("ignore", UserWarning)
    if crs==None:
        crs=dfa.crs
    return gpd.GeoDataFrame(pd.concat([dfa,dfb], ignore_index=True), crs=crs)

def gpd_concat_list(l:list, crs=None):
    import warnings
    warnings.simplefilter("ignore", UserWarning)
    if crs==None:
        crs=l[0].crs
    return gpd.GeoDataFrame(pd.concat(l), crs=crs)


def list_lines(road, stepsize):
    from shapely.ops import substring
    sublines = []
    for part in np.arange(start=0, stop=road.length, step=stepsize):
        sublines.append(substring(road, part, part+stepsize))
    return sublines  

def df_split_road(row, stepsize, cols, CRS_):
    road = row['geometry']
    #split road at coordinates
    sub_roads = list_lines(road, stepsize)
    len_seg_list = len(sub_roads)
    df_segments = gpd.GeoDataFrame({'geometry': sub_roads}|{col:[row[col]]*len_seg_list for col in cols if col!='geometry'}, crs=CRS_)
    df_segments['length'] = df_segments.geometry.length
    return df_segments

def list_of_nonexistant_nodes(df_edges, nodes):
    def get_coord(geo, ix):
        return geo.coords[ix]
    
    # for both the ingoing and outgoing nodes, add them to the nodes
    for col, i in zip(['nodeA','nodeB'], [0,-1]):
        #find coords of beginning or end of segment
        df_edges[col] = df_edges.geometry.apply(get_coord, ix=i)
        
    #find nodes that are not in nodes dataframe
    nodes['coordinates'] = [(c.x,c.y) for c in nodes.geometry]
    new_nodes = [c for col in ['nodeA','nodeB'] for c in df_edges[col].to_list() if c not in nodes.coordinates]

    #add the missing nodes    
    nodes = gpd_concat(nodes, gpd.GeoDataFrame({'geometry':[Point(c) for c in new_nodes], 
                                                'coordinates':new_nodes,
                                                 'osmid': [np.nan]*len(new_nodes),
                                                 'street_count': [2]*len(new_nodes),
                                                 'highway':[None]*len(new_nodes)}, 
                                               index=list(range(len(nodes),len(nodes)+len(new_nodes)))))
    
    #add node index to 
    nodes_index = {k:v for k,v in zip(nodes.coordinates,nodes.index)}
    for col in ['nodeA','nodeB']:
        df_edges[col] = df_edges[col].map(nodes_index)
        
    #add EPSG 4326 coordinates
    nodes2 = nodes.to_crs(4326)
    nodes['x'] = nodes2.geometry.x
    nodes['y'] = nodes2.geometry.y          
    return df_edges['nodeA'],df_edges['nodeB'],nodes


def segmentise_edges_gdf_with_accompanying_nodes_gdf(edges, nodes, MAX_SIZE_ROADS):
    nodes = nodes.reset_index()
    
    #split the edges that are longer than maximum size of roads
    b_split_edges = edges.geometry.length>MAX_SIZE_ROADS
    
    if sum(b_split_edges)==0: 
        raise Exception('All edges are shorter than ', MAX_SIZE_ROADS)
    print('Percentage of road entries that are longer than ', MAX_SIZE_ROADS, 'meter:',round(100*sum(b_split_edges)/len(edges), 2), '%')
    
    splt_edges_gdfs = edges[b_split_edges].apply(df_split_road, cols=edges.columns, stepsize=MAX_SIZE_ROADS, CRS_=edges.crs, axis=1)
    splt_edges = gpd_concat_list([gdf for gdf in splt_edges_gdfs], crs=edges.crs).reset_index(drop=True)
    splt_edges = splt_edges.drop_duplicates()

    #create needed nodes, add them to the nodes dataframe and refer to them in the splited edges by 'nodeA', 'nodeB'
    splt_edges['nodeA'],splt_edges['nodeB'],nodes = list_of_nonexistant_nodes(splt_edges, nodes)
    splt_edges = splt_edges.drop_duplicates()
    
    #do this too for the intital edges
    indexes = edges[~b_split_edges].index
    res1, res2, nodes = list_of_nonexistant_nodes(edges[~b_split_edges], nodes)
    edges.loc[indexes,'nodeA'] = pd.Series(res1, index=indexes)
    edges.loc[indexes,'nodeB'] = pd.Series(res2, index=indexes)

    #combine the old edges that were too short, and the new splitted edges, and set the right index
    df_edges = gpd_concat(edges[~b_split_edges], splt_edges)
    df_edges = df_edges.drop_duplicates(['nodeA','nodeB'])
    df_edges['length'] = df_edges.geometry.length
    df_edges['key'] = 0
    
    if any(pd.Series(list(df_edges.index)).value_counts()>1):
        print('There are still duplicates!')
    
    return df_edges.set_index(pd.MultiIndex.from_frame(df_edges[['nodeA', 'nodeB', 'key']]), drop=True).drop_duplicates(), nodes

def segmentise_edges_gdf_with_accompanying_nodes_gdf(edges, nodes, MAX_SIZE_ROADS):
    def create_nodes_from_edges(edges):
        new_nodes = list(set(flatten([[g.coords[0],g.coords[-1]] for g in edges.geometry])))
        nnodes = gpd.GeoDataFrame(columns=['id','coordinates','geometry'])

        nnodes['coordinates'] = new_nodes
        nnodes['id']= nnodes.index
        nnodes['geometry'] = [Point(c) for c in new_nodes]
        return nnodes

    def combine_existing_nodes_with_new_nodes(nodes, nnodes,edges):
        #combine the two, if a coordinate in the new nodes already exists, keep the row from the old nodes
        coordinates_og_nodes = [(g.x,g.y) for g in nodes.geometry]
        nodes['coordinates'] = coordinates_og_nodes

        nnodes = create_nodes_from_edges(edges)
        nnodes = nnodes[~nnodes.coordinates.isin(coordinates_og_nodes)]

        nodes = pd.concat([nodes,nnodes], ignore_index=True)
        nodes['id'] = nodes.index
        return nodes

    def assing_node_id_to_edges(edges, nodes):    
        dn = dict(zip(nodes.coordinates, nodes.id)) #nodes_coords_id_dictionary(nnodes)
        node_ids = [sorted([dn[g.coords[0]], dn[g.coords[-1]]]) for g in edges.geometry]

        edges['nodeA'] = [i[0] for i in node_ids]
        edges['nodeB'] = [i[1] for i in node_ids]
        return nodes, edges.nodeA, edges.nodeB

    nodes = nodes.reset_index()

    #split the edges that are longer than maximum size of roads
    b_split_edges = edges.geometry.length>MAX_SIZE_ROADS

    if sum(b_split_edges)==0: 
        raise Exception('All edges are shorter than ', MAX_SIZE_ROADS)
    print('Percentage of road entries that are longer than ', MAX_SIZE_ROADS, 'meter:',round(100*sum(b_split_edges)/len(edges), 2), '%')

    splt_edges_gdfs = edges[b_split_edges].apply(df_split_road, cols=edges.columns, stepsize=MAX_SIZE_ROADS, CRS_=edges.crs, axis=1)
    splt_edges = gpd_concat_list([gdf for gdf in splt_edges_gdfs], crs=edges.crs).reset_index(drop=True)
    splt_edges = splt_edges.drop_duplicates().reset_index(drop=True)
    df_edges = gpd_concat(edges[~b_split_edges], splt_edges)

    #create needed nodes, add them to the nodes dataframe and refer to them in the splited edges by 'nodeA', 'nodeB'
    nnodes= create_nodes_from_edges(df_edges)
    nodes = combine_existing_nodes_with_new_nodes(nodes, nnodes, df_edges)
    nodes, df_edges['nodeA'], df_edges['nodeB'] = assing_node_id_to_edges(df_edges, nodes)

    #combine the old edges that were too short, and the new splitted edges, and set the right index
    df_edges = df_edges.drop_duplicates(['nodeA','nodeB']).reset_index(drop=True)
    df_edges['length'] = df_edges.geometry.length
    df_edges['key'] = 0
    
    if any(pd.Series(list(df_edges.index)).value_counts()>1):
        print('There are still duplicates!')
    
    return df_edges.set_index(pd.MultiIndex.from_frame(df_edges[['nodeA', 'nodeB', 'key']]), drop=True).drop_duplicates(), nodes


def create_undirected_graph(nodes_df, edges_df):
    """
    Create an undirected NetworkX graph from nodes and edges DataFrames.

    Args:
    - nodes_df (pd.DataFrame): A DataFrame containing node IDs and coordinates.
      Must have columns:
        - 'node_id': Unique identifier for each node.
        - 'coordinates': A tuple (x, y) for node coordinates.
    - edges_df (pd.DataFrame): A DataFrame containing edge information.
      Must have columns:
        - 'nodeA': The source node.
        - 'nodeB': The target node.
        - 'length': The edge weight or length.

    Returns:
    - G (nx.Graph): A NetworkX undirected graph.
    """
    import networkx as nx
    import pandas as pd
    # Initialize an undirected graph
    G = nx.Graph()

    # Add nodes with coordinates as attributes
    for _, row in nodes_df.iterrows():
        node_id = row['id']
        x, y = row['coordinates']  # Unpack the coordinates tuple
        G.add_node(node_id, x=x, y=y)  # Add node with x, y attributes

    # Add edges with attributes
    for _, row in edges_df.iterrows():
        nodeA = row['nodeA']
        nodeB = row['nodeB']
        attributes = row.drop(['nodeA', 'nodeB']).to_dict()  # Other columns as attributes
        G.add_edge(nodeA, nodeB, **attributes)

    return G

